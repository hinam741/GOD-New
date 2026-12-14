
import math
import torch
import copy
from timm.models.layers import DropPath
import timm
from functools import partial
import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed
from timm.models.registry import register_model
import torch.nn.functional as F
from collections import OrderedDict
from utils.dynamic_split import LayerGate
import torch

class LoRALayer():
    def __init__(
        self, 
        r: int, 
        lora_alpha: int, 
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
class LinearList(nn.Linear, LoRALayer):
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)
        
        self.fan_in_fan_out = fan_in_fan_out
        self.lora_As = nn.ParameterList()  # 所有任务的A矩阵
        self.lora_Bs = nn.ParameterList()  # 所有任务的B矩阵
        self.lora_emaA = nn.Parameter(
            self.weight.new_zeros((r, self.in_features)),
            requires_grad=False  # 关键：直接禁用梯度
        )
        self.lora_emaB = nn.Parameter(
            self.weight.new_zeros((self.out_features, r)),
            requires_grad=False  # 关键：直接禁用梯度
        )
        self.task_scaling_EMA = lora_alpha / r
        self.task_scalings = []  # 每个任务的缩放因子
        # 冻结预训练权重
        self.weight.requires_grad = False
        self.reset_parameters()
        self.cur_loraid = self.num_lora_modules()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
    def startEMA(self):
        # 深拷贝数据（独立内存）
        self.lora_emaA.data.copy_(self.lora_As[-1].data)
        self.lora_emaB.data.copy_(self.lora_Bs[-1].data)
    def EMA(self, alpha):
        with torch.no_grad():  # 禁用梯度计算（EMA不需要梯度）
            self.lora_emaA.data.copy_(alpha * self.lora_emaA.data + (1.0 - alpha) * self.lora_As[-1].data)
            self.lora_emaB.data.copy_(alpha * self.lora_emaB.data + (1.0 - alpha) * self.lora_Bs[-1].data)
    def num_lora_modules(self) -> int:
        """获取当前已注册的LoRA任务数量"""
        return len(self.lora_As)

    def freeze_except_current(self):
        """冻结除最后一个LoRA模块外的所有LoRA模块（核心功能）"""
        last_idx = len(self.lora_As) - 1  # 获取最后一个LoRA模块的索引
        
        for i in range(len(self.lora_As)):
            if i != last_idx:  # 非最后一个模块
                self.lora_As[i].requires_grad_(False)
                self.lora_Bs[i].requires_grad_(False)
            else:  # 最后一个模块
                self.lora_As[i].requires_grad_(True)
                self.lora_Bs[i].requires_grad_(True)

    def add_task(self, r: int = None, lora_alpha: int = None):

        r = r or self.r
        lora_alpha = lora_alpha or self.lora_alpha
        scaling = lora_alpha / r

        lora_A = nn.Parameter(self.weight.new_zeros((r, self.in_features)))
        lora_B = nn.Parameter(self.weight.new_zeros((self.out_features, r)))

        nn.init.kaiming_uniform_(lora_A, a=math.sqrt(5))
        nn.init.zeros_(lora_B)
        if(len(self.lora_As) > 0):
            lora_A = copy.deepcopy(self.lora_As[-1])
            lora_B = copy.deepcopy(self.lora_Bs[-1])
        self.lora_As.append(lora_A)
        self.lora_Bs.append(lora_B)
        self.task_scalings.append(scaling)
        self.cur_loraid = len(self.lora_As) - 1
        self.freeze_except_current()
        return len(self.lora_As) - 1

    def train(self, mode: bool = True):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w  
        nn.Linear.train(self, mode)
    
    def forward(self, x: torch.Tensor, lora_ids: list = [0],ifEMA= False,
                gate=None, shared_id: int = 0):
        """gate: optional (alpha, beta) tuple for micro gating.

        When provided and the requested task differs from shared_id,
        output = alpha * Shared_LoRA(x) + beta * TaskSpecific_LoRA(x)
        (plus frozen pretrained weight), per Paper/3 Eq.(3).
        """
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        result = F.linear(x, T(self.weight), bias=self.bias)
        lora_output = torch.zeros_like(result)
        if(ifEMA):
            lora_A = self.lora_emaA
            lora_B = self.lora_emaB
            scaling = self.task_scaling_EMA
            # F4 (ema_gate_mix): on a gated block the coarse (EMA) path mixes like training,
            # alpha_bar * Shared_LoRA(x) + beta_bar * EMA_LoRA(x), with the gates averaged over tasks.
            if gate is not None and 0 <= shared_id < len(self.lora_As):
                alpha, beta = gate
                d = self.lora_dropout(x)
                shared_out = (d @ self.lora_As[shared_id].transpose(0, 1) @ self.lora_Bs[shared_id].transpose(0, 1)) \
                    * self.task_scalings[shared_id]
                ema_out = (d @ lora_A.transpose(0, 1) @ lora_B.transpose(0, 1)) * scaling
                lora_output = alpha * shared_out + beta * ema_out
                result += lora_output
                return {'result': result, 'loraValue': lora_output}
            lora_output += self.lora_dropout(x) @ lora_A.transpose(0, 1) @ lora_B.transpose(0, 1)
            lora_output = lora_output * scaling
            result += lora_output
            return {'result': result, 'loraValue': lora_output}
        else:
            # Micro-gating path: exactly one task id requested
            if gate is not None and len(lora_ids) == 1 and lora_ids[0] != shared_id \
                    and 0 <= shared_id < len(self.lora_As) and 0 <= lora_ids[0] < len(self.lora_As):
                alpha, beta = gate
                task_id = lora_ids[0]
                sA, sB, tA, tB = self.lora_As[shared_id], self.lora_Bs[shared_id], \
                    self.lora_As[task_id], self.lora_Bs[task_id]
                s_scale, t_scale = self.task_scalings[shared_id], self.task_scalings[task_id]
                d = self.lora_dropout(x)
                shared_out = (d @ sA.transpose(0, 1) @ sB.transpose(0, 1)) * s_scale
                task_out = (d @ tA.transpose(0, 1) @ tB.transpose(0, 1)) * t_scale
                lora_output = alpha * shared_out + beta * task_out
                result += lora_output
                return {'result': result, 'loraValue': lora_output}
            for lora_id in lora_ids:
                if 0 <= lora_id < len(self.lora_As):
                    lora_A = self.lora_As[lora_id]
                    lora_B = self.lora_Bs[lora_id]
                    scaling = self.task_scalings[lora_id]

                    # 应用LoRA适配器
                    lora_output += self.lora_dropout(x) @ lora_A.transpose(0, 1) @ lora_B.transpose(0, 1)
                    lora_output = lora_output * scaling
                    result += lora_output

            return    {'result': result,  'loraValue': lora_output  }
    def freeze_lora(self, lora_ids: list, A_loras: bool,B_loras:bool):
        """
        冻结指定的 LoRA 模块的参数（lora_A 和 lora_B）。
        :param freeze_lora_ids: 需要冻结的 LoRA 模块的索引列表
        """
        for lora_id in lora_ids:
            if 0 <= lora_id < len(self.lora_As):
                if(A_loras):self.lora_As[lora_id].requires_grad = False
                if(B_loras):self.lora_Bs[lora_id].requires_grad = False
            else:
                raise ValueError(f"Invalid lora_id {lora_id}: it must be between 0 and {len(self.lora_As)-1}.")

    def unfreeze_lora(self, lora_ids: list):
        for lora_id in lora_ids:
            if 0 <= lora_id < len(self.lora_As):
                self.lora_As[lora_id].requires_grad = True
                self.lora_Bs[lora_id].requires_grad = True
            else:
                raise ValueError(f"Invalid lora_id {lora_id}: it must be between 0 and {len(self.lora_As) - 1}.")

    def copy_lora_weights(self, loraidA: int, loraidB: int,A_loras: bool,B_loras:bool):
        if 0 <= loraidA < len(self.lora_As) and 0 <= loraidB < len(self.lora_As):
            # 将 loraidA 的权重赋值给 loraidB
            if(A_loras):self.lora_As[loraidB] = self.lora_As[loraidA].clone()
            if(B_loras):self.lora_Bs[loraidB] = self.lora_Bs[loraidA].clone()
        else:
            raise ValueError(f"Invalid lora_id. loraidA should be between 0 and {len(self.lora_As)-1}, "
                            f"and loraidB should be between 0 and {len(self.lora_As)-1}.")

    def copy_from(self, src_id: int, dst_id: int):
        """F1: overwrite the values of LoRA `dst_id` with those of LoRA `src_id`, in place.
        Unlike copy_lora_weights (which rebinds the ParameterList entry to a clone) this keeps the
        same Parameter object, so any optimizer / hook holding it stays valid."""
        n = len(self.lora_As)
        if not (0 <= src_id < n and 0 <= dst_id < n):
            raise ValueError(f"Invalid lora ids: src {src_id}, dst {dst_id}, have {n} LoRA modules.")
        with torch.no_grad():
            self.lora_As[dst_id].data.copy_(self.lora_As[src_id].data)
            self.lora_Bs[dst_id].data.copy_(self.lora_Bs[src_id].data)

    
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., config=None):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.config =config
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.q_proj = LinearList(dim, dim, bias=qkv_bias, r=config.r, lora_alpha=config.lora_alpha, 
                             lora_dropout=config.lora_dropout, fan_in_fan_out=False)
        self.k_proj = LinearList(dim, dim, bias=qkv_bias, r=config.r, lora_alpha=config.lora_alpha, 
                             lora_dropout=config.lora_dropout, fan_in_fan_out=False)
        self.v_proj = LinearList(dim, dim, bias=qkv_bias, r=config.r, lora_alpha=config.lora_alpha, 
                             lora_dropout=config.lora_dropout, fan_in_fan_out=False)
        self.cur_loraid = 0
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
    def add_task(self):
        self.cur_loraid = self.q_proj.add_task()
        self.k_proj.add_task()
        self.v_proj.add_task()
    def startEMA(self):
        # 深拷贝数据（独立内存）
        self.q_proj.startEMA()
        self.k_proj.startEMA()
        self.v_proj.startEMA()
    def EMA(self,alpha):
        # 深拷贝数据（独立内存）
        self.q_proj.EMA(alpha)
        self.k_proj.EMA(alpha)
        self.v_proj.EMA(alpha)

    def freeze_lora(self,lora_ids: list, A_loras: bool,B_loras:bool):
        self.q_proj.freeze_lora(lora_ids,A_loras,B_loras)
        self.k_proj.freeze_lora(lora_ids,A_loras,B_loras)
        self.v_proj.freeze_lora(lora_ids,A_loras,B_loras)
    def unfreeze_lora(self,lora_ids: list):
        self.q_proj.unfreeze_lora(lora_ids)
        self.k_proj.unfreeze_lora(lora_ids)
        self.v_proj.unfreeze_lora(lora_ids)
    def copy_lora_weights(self, loraidA: int, loraidB: int,A_loras: bool,B_loras:bool):
        self.q_proj.copy_lora_weights(loraidA,loraidB,A_loras,B_loras)
        self.k_proj.copy_lora_weights(loraidA,loraidB,A_loras,B_loras)
        self.v_proj.copy_lora_weights(loraidA,loraidB,A_loras,B_loras)   
    def copy_from(self, src_id: int, dst_id: int):
        self.q_proj.copy_from(src_id, dst_id)
        self.k_proj.copy_from(src_id, dst_id)
        self.v_proj.copy_from(src_id, dst_id)

    def forward(self, x,lora_ids=[0],ifEMA=False, gate=None):
        B, N, C = x.shape

        q = self.q_proj(x,lora_ids,ifEMA, gate=gate)['result']
        k = self._shape(self.k_proj(x,lora_ids,ifEMA, gate=gate)['result'], -1, B).view(B * self.num_heads, -1, self.head_dim)
        v = self._shape(self.v_proj(x,lora_ids,ifEMA, gate=gate)['result'], -1, B).view(B * self.num_heads, -1, self.head_dim)
        q = self._shape(q, N, B).view(B * self.num_heads, -1, self.head_dim)

        # attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = torch.bmm(q, k.transpose(1, 2)) * self.scale

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_probs = self.attn_drop(attn_weights)
        attn_output = torch.bmm(attn_probs, v)

        attn_output = attn_output.view(B, self.num_heads, N, self.head_dim)
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(B, N, C)

        x = self.proj(attn_output)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, config=None, layer_id=None):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,config=self.config)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.cur_loraid = 0
        self.fc1 = nn.Linear(dim, mlp_hidden_dim)
        self.fc2 = nn.Linear(mlp_hidden_dim, dim)
        self.act = act_layer()
        self.mlp_drop = nn.Dropout(drop)
    def unfreeze_lora(self,lora_ids):
        self.attn.unfreeze_lora(lora_ids)
    def add_task(self):
        self.cur_loraid = self.attn.add_task()
    def freeze_lora(self,lora_ids: list, A_loras: bool,B_loras:bool):
        self.attn.freeze_lora(lora_ids,A_loras,B_loras)
    def startEMA(self):
        # 深拷贝数据（独立内存）
        self.attn.startEMA()
    def EMA(self,alpha):
        # 深拷贝数据（独立内存）
        self.attn.EMA(alpha)
    def copy_lora_weights(self, loraidA: int, loraidB: int,A_loras: bool,B_loras:bool):
        self.attn.copy_lora_weights(loraidA,loraidB,A_loras,B_loras)
    def copy_from(self, src_id: int, dst_id: int):
        self.attn.copy_from(src_id, dst_id)

    def forward(self, x,lora_ids=[0],ifEMA=False, gate=None):
        x = x + self.drop_path(self.attn(self.norm1(x),lora_ids,ifEMA, gate=gate))
        residual = x
        x = self.mlp_drop(self.act(self.fc1(self.norm2(x))))
        x = self.drop_path(self.mlp_drop(self.fc2(x)))
        x = residual + x
        return x



class VisionTransformer(nn.Module):
    def __init__(self, global_pool=False, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', tuning_config=None):
        super().__init__()


        print("I'm using ViT.")
        self.tuning_config = tuning_config
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        self.cur_loraid = 0
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        self.select=9
        # Dynamic & Adaptive Layer Splitting (Paper/1 + Paper/3):
        # per-block learnable gates mixing Shared LoRA (task 0) and
        # current Task-specific LoRA. Disabled by default -> exact paper behavior.
        self.use_gating = False
        self.k_history = []
        # --- Dynamic split config (defaults reproduce the static paper) ---
        # K_coarse = global shared-trunk depth for the coarse/refined cache
        #            (== the paper's fixed k = 9).
        # K_floor  = universal shared depth; a domain-shifted task may lower its
        #            split point k_t down to K_floor (never below).
        self.dynamic_split = False
        self.K_coarse = 9
        self.K_floor = 6
        self.gate_beta_min = 0.0
        # E14: gates are applied only on blocks idx >= gate_min_block (0 = every block,
        # the earlier behaviour). Setting it to K_coarse keeps the shared trunk
        # (blocks 0..K_coarse-1, the part the EMA / coarse cache runs) free of gates,
        # so the EMA trunk matches the function that was trained.
        self.gate_min_block = 0
        # E15: gate_scope = "global" (default) -> gate on blocks idx >= gate_min_block for every task
        # (E14 behaviour); "task_k" -> gate on blocks idx >= max(gate_min_block, k_t of that task),
        # i.e. only on the blocks whose task LoRA is actually trained.
        self.gate_scope = "global"
        # F1 / F2 (dynamic split only, both off by default = earlier behaviour):
        #   lora_init_shared   : a new task's LoRA on blocks < K_coarse starts from LoRA 0 (task 0), not from the previous task
        #   ema_shallow_frozen : EMA() leaves blocks < K_coarse untouched (they stay equal to LoRA 0 after startEMA)
        # With both on, the shared trunk (blocks 0..K_coarse-1) seen by the coarse / refined caches is exactly LoRA 0.
        self.lora_init_shared = False
        self.ema_shallow_frozen = False
        # F4 (off by default): with gating on, the coarse (EMA) pass applies on every gated block above the
        # coarse cache the mean gate of the tasks learned so far (alpha_bar * LoRA 0 + beta_bar * EMA),
        # instead of the EMA adapter alone. Caches (SL_x, _SL_floor) and hence Refined are unchanged.
        self.ema_gate_mix = False
        # F3 (dynamic split only, off by default): Refined re-encodes EVERY task (also k_t >= K_coarse) from the
        # floor cache and runs blocks K_floor..depth-1 exactly as in training (that task's LoRA and gates).
        self.refined_from_floor = False
        # Soft-k (stage 1, off by default): blocks whose per-task gate is learned on a held-out split of the
        # task's data instead of the training split. These gates get their own floor / initial beta.
        # Empty list = earlier behaviour (every gate built with gate_beta_min, beta = 0.5 at init).
        self.gate_ho_blocks = []
        self.gate_ho_beta_min = 0.0
        self.gate_ho_init_beta = 0.5
        # ReGOD: when set, F4 averages the gates of tasks 1 .. ema_gate_upto-1 only (the Coarse path as it was
        # before the newest task), so features of the previous Coarse model can be extracted after add_task.
        self.ema_gate_upto = None
        self.select_per_task = {}      # task_id -> split point k_t
        self._SL_floor = None          # cache of feature at depth K_floor (EMA pass)
        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.Sequential(*[
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                config=tuning_config, layer_id=i,
            )
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.depth = depth
        self.layer_gates = nn.ModuleList([LayerGate() for _ in range(depth)])
        # Per-task gates (Level-2 micro gating). Each task owns its own gates so
        # that training a new task never changes how old tasks are computed.
        self.per_task_gates = nn.ModuleList()

        # Representation layer
        if representation_size and not distilled:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = None
        if distilled:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

        self.global_pool = global_pool
        if self.global_pool:
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm
    def init_weights(self, mode=''):
        raise NotImplementedError()
    def add_task(self):
        for block in self.blocks:
            self.cur_loraid =block.add_task()
        # F1: shared trunk = LoRA 0. LinearList.add_task copied the previous task's LoRA; overwrite the
        # blocks of the shared trunk (< K_coarse) with LoRA 0 so every task starts from the same trunk.
        # (new id from the LoRA count: Block.add_task / Attention.add_task do not return the id)
        new_id = len(self.blocks[0].attn.q_proj.lora_As) - 1
        if self.lora_init_shared and new_id > 0:
            for idx in range(min(self.K_coarse, len(self.blocks))):
                self.blocks[idx].copy_from(0, new_id)
        # Grow a fresh set of per-task gates for this task (micro gating).
        ho = set(self.gate_ho_blocks)
        self.per_task_gates.append(
            nn.ModuleList([LayerGate(beta_min=self.gate_ho_beta_min, init_beta=self.gate_ho_init_beta)
                           if idx in ho else LayerGate(beta_min=self.gate_beta_min)
                           for idx in range(self.depth)])
        )

    def configure_split(self, dynamic=False, K_coarse=9, K_floor=6,
                        use_gating=False, gate_beta_min=0.0, gate_min_block=0,
                        gate_scope="global", lora_init_shared=False, ema_shallow_frozen=False,
                        ema_gate_mix=False, refined_from_floor=False,
                        gate_ho_blocks=None, gate_ho_beta_min=0.0, gate_ho_init_beta=0.5):
        """Set up dynamic layer-splitting. Call right after model creation.

        With dynamic=False the model behaves exactly like the static paper.
        """
        self.dynamic_split = bool(dynamic)
        self.K_coarse = int(K_coarse)
        self.K_floor = int(K_floor)
        self.use_gating = bool(use_gating)
        self.gate_beta_min = float(gate_beta_min)
        self.gate_min_block = max(0, int(gate_min_block))
        if gate_scope not in ("global", "task_k"):
            raise ValueError("gate_scope must be 'global' or 'task_k', got {!r}".format(gate_scope))
        self.gate_scope = gate_scope
        # F1 / F2 only make sense with a dynamic split; with a static split they are ignored.
        self.lora_init_shared = bool(dynamic and lora_init_shared)
        self.ema_shallow_frozen = bool(dynamic and ema_shallow_frozen)
        # F4 needs gates; it works with a static or a dynamic split.
        self.ema_gate_mix = bool(use_gating and ema_gate_mix)
        self.refined_from_floor = bool(dynamic and refined_from_floor)
        # Soft-k: held-out gates only make sense where a gate is applied (use_gating, idx >= gate_min_block).
        ho = sorted(set(int(i) for i in (gate_ho_blocks or [])))
        if ho and not self.use_gating:
            raise ValueError("gate_ho_blocks needs use_gating = True")
        if ho and (ho[0] < self.gate_min_block or ho[-1] >= self.depth):
            raise ValueError("gate_ho_blocks {} must lie in [gate_min_block = {}, depth = {})".format(
                ho, self.gate_min_block, self.depth))
        self.gate_ho_blocks = ho
        self.gate_ho_beta_min = float(gate_ho_beta_min)
        self.gate_ho_init_beta = float(gate_ho_init_beta)
        self.select = int(K_coarse)

    def get_task_k(self, task_id):
        """Split point k_t for a task (defaults to K_coarse = natural task)."""
        return int(self.select_per_task.get(task_id, self.K_coarse))

    def gate_start(self, task_id):
        """First block index on which task_id's gate is applied (E14 / E15)."""
        if self.gate_scope == "task_k":
            return max(self.gate_min_block, self.get_task_k(task_id))
        return self.gate_min_block

    def freeze_lora(self,lora_ids: list, A_loras: bool,B_loras:bool):
        for block in self.blocks:
            block.freeze_lora(lora_ids,A_loras,B_loras)

    def unfreeze_lora(self,lora_ids,select=9):
        # `select` here is the per-task split point k_t: blocks [k_t, depth)
        # are opened (task-specific), blocks [0, k_t) stay shared/frozen.
        lengh1 = int(select)
        if not hasattr(self, 'k_history'):
            self.k_history = []
        self.k_history.append(lengh1)
        # Record k_t for this task (used by the two-tier refined inference).
        for lid in lora_ids:
            self.select_per_task[int(lid)] = lengh1
        # In static mode the global trunk depth == k_t. In dynamic mode the
        # coarse-trunk cache depth MUST stay at K_coarse (global) so the
        # single-trunk fast path and TL_ema remain well-defined; per-task depth
        # is tracked separately in select_per_task.
        if not self.dynamic_split:
            self.select = lengh1
        else:
            self.select = int(self.K_coarse)
        for block in self.blocks[lengh1:]:
            block.unfreeze_lora(lora_ids)
        print(lengh1)
    def set_task_gating(self, enabled=True):
        """Enable/disable micro gating (Shared vs Task-specific mixing)."""
        self.use_gating = enabled
    def get_gate_weights(self):
        """Return list of (alpha, beta) per block for logging/analysis."""
        out = []
        for g in self.layer_gates:
            a, b = g.weights()
            out.append((a.item(), b.item()))
        return out
    def get_task_gate_weights(self, task_id):
        """E16: (alpha, beta) of every block for one task's micro gates, plus whether the
        gate is actually applied on that block (use_gating and idx >= gate_start(task_id)).
        alpha = weight of Shared LoRA (task 0), beta = weight of the task LoRA."""
        out = []
        if not (0 <= task_id < len(self.per_task_gates)):
            return out
        with torch.no_grad():
            for idx, g in enumerate(self.per_task_gates[task_id]):
                a, b = g.weights()
                out.append((float(a), float(b), bool(self.use_gating and idx >= self.gate_start(task_id))))
        return out
    def ema_gate_weights(self, first_block=0):
        """F4: per block, the gate (alpha_bar, beta_bar) averaged over the tasks 1..T learned so far,
        counting a task only on the blocks where its gate is applied (idx >= gate_start(task)).
        Blocks below `first_block` or with no applied gate get None. alpha = weight of LoRA 0."""
        out = [None] * len(self.blocks)
        n = len(self.per_task_gates)
        if getattr(self, "ema_gate_upto", None) is not None:
            n = min(n, int(self.ema_gate_upto))
        if not self.use_gating or n < 2:
            return out
        with torch.no_grad():
            for idx in range(max(0, int(first_block)), len(self.blocks)):
                alphas = [self.per_task_gates[t][idx].weights()[0] for t in range(1, n)
                          if idx >= self.gate_start(t)]
                if alphas:
                    a = torch.stack([v.detach() for v in alphas]).mean()
                    out[idx] = (a, 1.0 - a)
        return out

    def gate_params(self, task_id, blocks):
        """Soft-k: parameters (gate logits) of task_id's gates on the given blocks."""
        if not (0 <= task_id < len(self.per_task_gates)):
            return []
        out = []
        for idx in blocks:
            out.extend(list(self.per_task_gates[task_id][int(idx)].parameters()))
        return out

    def soft_depth(self, task_id, blocks):
        """Soft-k: soft split depth of task_id over `blocks` = min(blocks) + sum of alpha (weight of LoRA 0).
        For blocks [7, 8]: k_soft = 7 + alpha_7 + alpha_8, in [7, 9]; 9 = the static k = 9 path."""
        blocks = sorted(int(i) for i in blocks)
        if not blocks or not (0 <= task_id < len(self.per_task_gates)):
            return None
        with torch.no_grad():
            return float(blocks[0] + sum(float(self.per_task_gates[task_id][i].weights()[0]) for i in blocks))

    def startEMA(self):
        for block in self.blocks:
            block.startEMA()
    def EMA(self,alpha):
        for idx, block in enumerate(self.blocks):
            # F2: keep the shared trunk of the EMA adapter equal to LoRA 0 (set by startEMA after task 0)
            if self.ema_shallow_frozen and idx < self.K_coarse:
                continue
            block.EMA(alpha)
    def shared_trunk_deviation(self, task_id, k_t):
        """F1 / F2 check (logging only). Returns
        (max |LoRA_task - LoRA_0| over blocks < k_t, max |EMA - LoRA_0| over blocks < K_coarse),
        over q / k / v A and B matrices. Both are 0 when F1 + F2 hold; None if task_id has no LoRA."""
        dev_task, dev_ema = 0.0, 0.0
        with torch.no_grad():
            for idx, blk in enumerate(self.blocks):
                for proj in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj):
                    if task_id >= len(proj.lora_As):
                        return None
                    if idx < int(k_t):
                        dev_task = max(dev_task,
                                       float((proj.lora_As[task_id] - proj.lora_As[0]).abs().max()),
                                       float((proj.lora_Bs[task_id] - proj.lora_Bs[0]).abs().max()))
                    if idx < self.K_coarse:
                        dev_ema = max(dev_ema,
                                      float((proj.lora_emaA - proj.lora_As[0]).abs().max()),
                                      float((proj.lora_emaB - proj.lora_Bs[0]).abs().max()))
        return dev_task, dev_ema
    def copy_lora_weights(self, loraidA: int, loraidB: int,A_loras: bool,B_loras:bool):
        for block in self.blocks:
            block.copy_lora_weights(loraidA,loraidB,A_loras,B_loras)
    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'dist_token'}

    def get_classifier(self):
        if self.dist_token is None:
            return self.head
        else:
            return self.head, self.head_dist

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        if self.num_tokens == 2:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x,lora_ids = [0],ifEMA=False):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        SL_x = None
        self._SL_floor = None
        # Depth at which the (global) coarse shared feature is cached.
        cache_coarse = (self.K_coarse if self.dynamic_split else self.select)
        # Per-task gate selection (micro gating) only on the single-id train path.
        gate_task = lora_ids[0] if (len(lora_ids) == 1) else None
        g_start = self.gate_start(gate_task) if gate_task is not None else 0
        # F4: mean gates for the coarse (EMA) pass, only above the coarse cache so SL_x / _SL_floor stay as before.
        ema_g = self.ema_gate_weights(first_block=cache_coarse) if (ifEMA and self.ema_gate_mix) else None
        for idx, blk in enumerate(self.blocks):
            g = None
            if self.use_gating and not ifEMA and gate_task is not None \
                    and idx >= g_start \
                    and 0 <= gate_task < len(self.per_task_gates):
                g = self.per_task_gates[gate_task][idx].weights()
            elif ema_g is not None:
                g = ema_g[idx]
            x = blk(x,lora_ids,ifEMA, gate=g)
            if ifEMA and idx == cache_coarse - 1:
                SL_x = x
            if ifEMA and self.dynamic_split and idx == self.K_floor - 1:
                self._SL_floor = x
        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]

        return outcome,SL_x

    def forward_trunk(self, x, depth=None):
        """TRACE: token sequence at the output of block select-1 (the shared trunk, LoRA 0, no gate).
        Valid only for a static split whose gates start at or above `select`: then every task's path is
        identical to this up to block select-1 and the trunk is frozen after task 0."""
        if self.dynamic_split:
            raise ValueError("forward_trunk needs a static split (split_strategy fixed)")
        depth = int(self.select if depth is None else depth)
        if self.use_gating and self.gate_min_block < depth:
            raise ValueError("forward_trunk needs gate_min_block >= trunk depth ({} < {})".format(self.gate_min_block, depth))
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for idx in range(depth):
            x = self.blocks[idx](x, [0])
        return x

    def forward(self, x,lora_ids=[0],ifEMA=False):
        x,SL_x = self.forward_features(x,lora_ids,ifEMA)
        if self.head_dist is not None:
            x, x_dist = self.head(x[0]), self.head_dist(x[1])  # x must be a tuple
            if self.training and not torch.jit.is_scripting():
                # during inference, return the average of both classifier predictions
                return x, x_dist
            else:
                return (x + x_dist) / 2
        else:
            x = self.head(x)
        return x,SL_x
    def forward_SL(self,x,lora_ids):
        # Static refined path: apply the same per-task gates as in training (single task id),
        # on the same blocks (idx >= gate_min_block). Without gating _task_gate returns None.
        single = lora_ids[0] if len(lora_ids) == 1 else None
        for j, blk in enumerate(self.blocks[self.select:]):
            g = self._task_gate(single, self.select + j) if single is not None else None
            x = blk(x, lora_ids, gate=g)
        return self._finalize(x)

    def _finalize(self, x):
        """Shared tail (norm + optional global pool + head) used by refined mode."""
        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]
        if self.head_dist is not None:
            x, x_dist = self.head(outcome[0]), self.head_dist(outcome[1])
            if self.training and not torch.jit.is_scripting():
                return x, x_dist
            else:
                return (x + x_dist) / 2
        return self.head(outcome)

    def _task_gate(self, task_id, idx):
        if self.use_gating and 0 <= task_id < len(self.per_task_gates) and idx >= self.gate_start(task_id):
            return self.per_task_gates[task_id][idx].weights()
        return None

    def forward_SL_dynamic(self, x_coarse, x_floor, task_id, k_t):
        """Two-tier refined-mode feature for `task_id` given its split point k_t.

        Natural task (k_t >= K_coarse) OR static mode: run deep blocks on the
            coarse cache -> identical fast path to the static method.
        Shifted task (k_t < K_coarse): re-encode from the floor cache, running
            shared blocks [K_floor:k_t] (LoRA id 0) then task blocks [k_t:].
        """
        if self.dynamic_split and self.refined_from_floor and x_floor is not None:
            # F3: no task trains blocks < K_floor (k_t >= K_floor), so every task's LoRA and the EMA adapter equal
            # LoRA 0 there and x_floor matches the training path of every task. From K_floor on, run the task's own
            # path: its LoRA (== LoRA 0 below k_t when lora_init_shared is on) and its gates.
            x = x_floor
            for idx in range(self.K_floor, len(self.blocks)):
                x = self.blocks[idx](x, [task_id], gate=self._task_gate(task_id, idx))
            return self._finalize(x)
        if (not self.dynamic_split) or k_t >= self.K_coarse or x_floor is None:
            x = x_coarse
            for idx in range(self.K_coarse, len(self.blocks)):
                x = self.blocks[idx](x, [task_id], gate=self._task_gate(task_id, idx))
            return self._finalize(x)
        x = x_floor
        for idx in range(self.K_floor, k_t):
            x = self.blocks[idx](x, [0])                      # shared LoRA segment
        for idx in range(k_t, len(self.blocks)):
            x = self.blocks[idx](x, [task_id], gate=self._task_gate(task_id, idx))
        return self._finalize(x)






def vit_base_patch16_224(pretrained=False, **kwargs):
    
    model = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    checkpoint_model=timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    state_dict = checkpoint_model.state_dict()
    for key in list(state_dict.keys()):
        if 'qkv.weight' in key:
            qkv_weight = state_dict.pop(key)
            q_weight = qkv_weight[:768]
            k_weight = qkv_weight[768:768*2]
            v_weight = qkv_weight[768*2:]
            state_dict[key.replace('qkv.weight', 'q_proj.weight')] = q_weight
            state_dict[key.replace('qkv.weight', 'k_proj.weight')] = k_weight
            state_dict[key.replace('qkv.weight', 'v_proj.weight')] = v_weight
        elif 'qkv.bias' in key:
            qkv_bias = state_dict.pop(key)
            q_bias = qkv_bias[:768]
            k_bias = qkv_bias[768:768*2]
            v_bias = qkv_bias[768*2:]
            state_dict[key.replace('qkv.bias', 'q_proj.bias')] = q_bias
            state_dict[key.replace('qkv.bias', 'k_proj.bias')] = k_bias
            state_dict[key.replace('qkv.bias', 'v_proj.bias')] = v_bias
    # second, modify the mlp.fc.weight to match fc.weight
    for key in list(state_dict.keys()):
        if 'mlp.fc' in key:
            fc_weight = state_dict.pop(key)
            state_dict[key.replace('mlp.', '')] = fc_weight

    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)
    print(model)
    for name, p in model.named_parameters():
        if name in msg.missing_keys:
            p.requires_grad = True
        else:
            p.requires_grad = False 


    return model



def vit_base_patch16_224_in21k_adapter(pretrained=False, **kwargs):
    
    model = VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)

    checkpoint_model=timm.create_model("vit_base_patch16_224_in21k", pretrained=True, num_classes=0)
    state_dict = checkpoint_model.state_dict()
    for key in list(state_dict.keys()):
        if 'qkv.weight' in key:
            qkv_weight = state_dict.pop(key)
            q_weight = qkv_weight[:768]
            k_weight = qkv_weight[768:768*2]
            v_weight = qkv_weight[768*2:]
            state_dict[key.replace('qkv.weight', 'q_proj.weight')] = q_weight
            state_dict[key.replace('qkv.weight', 'k_proj.weight')] = k_weight
            state_dict[key.replace('qkv.weight', 'v_proj.weight')] = v_weight
        elif 'qkv.bias' in key:
            qkv_bias = state_dict.pop(key)
            q_bias = qkv_bias[:768]
            k_bias = qkv_bias[768:768*2]
            v_bias = qkv_bias[768*2:]
            state_dict[key.replace('qkv.bias', 'q_proj.bias')] = q_bias
            state_dict[key.replace('qkv.bias', 'k_proj.bias')] = k_bias
            state_dict[key.replace('qkv.bias', 'v_proj.bias')] = v_bias
    for key in list(state_dict.keys()):
        if 'mlp.fc' in key:
            fc_weight = state_dict.pop(key)
            state_dict[key.replace('mlp.', '')] = fc_weight

    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)
    for name, p in model.named_parameters():
        if name in msg.missing_keys:
            p.requires_grad = True
        else:
            p.requires_grad = False 
    return model

