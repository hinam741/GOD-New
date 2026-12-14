import copy
import logging
import torch
from torch import nn
from backbone.linears import ArcFace,Multi_lora_etf
import timm

def get_backbone(args, pretrained=False):
    name = args["backbone_type"].lower()
    if '_lora' in name:
        if args["model_name"] ==  "GOD":
            from backbone import Lora_vit
            from easydict import EasyDict
            tuning_config = EasyDict(
                d_model=768,
                # VPT related
                vpt_on=False,
                vpt_num=0,
                r=16, lora_alpha=1, lora_dropout=0.
            )
            if name == "vit_base_patch16_224_lora":
                model = Lora_vit.vit_base_patch16_224(num_classes=0,
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)
                model.out_dim=768
            else:
                raise NotImplementedError("Unknown type {}".format(name))
            return model.eval()
    else:
        raise NotImplementedError("Unknown type {}".format(name))


class BaseNet(nn.Module):
    def __init__(self, args, pretrained):
        super(BaseNet, self).__init__()

        print('This is for the BaseNet initialization.')
        self.backbone = get_backbone(args, pretrained)
        print('After BaseNet initialization.')
        self.fc = None
        self._device = args["device"][0]

        if 'resnet' in args['backbone_type']:
            self.model_type = 'cnn'
        else:
            self.model_type = 'vit'

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def extract_vector(self, x):
        if self.model_type == 'cnn':
            self.backbone(x)['features']
        else:
            return self.backbone(x)

    def forward(self, x):
        if self.model_type == 'cnn':
            x = self.backbone(x)
            out = self.fc(x['features'])
            out.update(x)
        else:
            x = self.backbone(x)
            out = self.fc(x)
            out.update({"features": x})

        return out

    def update_fc(self, nb_classes):
        pass

    def generate_fc(self, in_dim, out_dim):
        pass

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self
class IncrementalNet_ETF_mutli_lora(BaseNet):
    def __init__(self, args, pretrained, gradcam=False):
        super().__init__(args, pretrained)
        self.gradcam = gradcam
        if hasattr(self, "gradcam") and self.gradcam:
            self._gradcam_hooks = [None, None]
            self.set_gradcam_hook()
        self.cosine_fc = None
        self.simple_fc = None
        self.args = args
        self._cur_task = -1
        # Configure dynamic layer-splitting (defaults reproduce the static paper).
        self.backbone.configure_split(
            dynamic=(args.get("split_strategy", "fixed") == "dynamic"),
            K_coarse=int(args.get("K_coarse", args.get("free", 9))),
            K_floor=int(args.get("K_floor", 6)),
            use_gating=bool(args.get("use_gating", False)),
            gate_beta_min=float(args.get("gate_beta_min", 0.0)),
            gate_min_block=int(args.get("gate_min_block", 0)),
            gate_scope=str(args.get("gate_scope", "global")),
            lora_init_shared=bool(args.get("lora_init_shared", False)),
            ema_shallow_frozen=bool(args.get("ema_shallow_frozen", False)),
            ema_gate_mix=bool(args.get("ema_gate_mix", False)),
            refined_from_floor=bool(args.get("refined_from_floor", False)),
            # Soft-k (stage 1): held-out gates only when gate_learn = "heldout"; otherwise no gate changes.
            gate_ho_blocks=(list(args.get("gate_ho_blocks", [7, 8]))
                            if str(args.get("gate_learn", "train")) == "heldout" else []),
            gate_ho_beta_min=float(args.get("gate_ho_beta_min", 0.0)),
            gate_ho_init_beta=float(args.get("gate_ho_init_beta", 0.5)),
        )

    def update_fc(self, nb_classes, Hiddensize, increment):
        fc = self.generate_ETFfc(self.feature_dim, nb_classes, Hiddensize, increment)
        self.fc = fc
    def generate_ETFfc(self, in_dim, out_dim, Hiddensize, increment):
        return Multi_lora_etf(
            out_dim, in_dim, Hiddensize, increment,
            k_strategy=self.args.get("k_strategy", "fixed"),
            k=self.args.get("k", 1),
            k_min=self.args.get("k_min", 1),
            k_max=self.args.get("k_max", out_dim),
            k_temperature=self.args.get("k_temperature", 1.0),
        )
    def generate_simplefc(self, in_dim, out_dim):
        fc = ArcFace(in_dim, out_dim, s=self.args.get("s", 30.0), m=self.args["m"])
        return fc
    def update_simplefc(self, nb_classes):
        fc = self.generate_simplefc(self.feature_dim, nb_classes)
        del self.simple_fc
        self.simple_fc = fc

    def forward(self, x, loraid,Train=False):
        if self.model_type == 'cnn':
            for  i in range(loraid):
                x = self.backbone(x, [i])
                out = self.fc(x["features"])
                out.update(x)
        else:
            output={}
            logits = []
            if(Train==False):
                for i in range(loraid+1):
                    feature,_ = self.backbone(x, [i])
                    out = self.fc(feature,i)
                    logits.append(out)
                logits = torch.cat(logits, dim=1)
                output["logits"] = logits
            else:
                feature,_ = self.backbone(x, [loraid])
                out = self.fc(feature, loraid)
                output["logits"] = out
                output["feature"] = feature
        return output

    def forward_EMA(self, x):
        output={}
        logits = []
        feature,SL_x = self.backbone(x, [],True)
        for i in range(self._cur_task+1):
            out = self.fc(feature,i)
            logits.append(out)
        logits = torch.cat(logits, dim=1)
        output["logits"] = logits
        output["SL_x"] = SL_x
        output["SL_floor"] = getattr(self.backbone, "_SL_floor", None)
        output["feature"] = feature      # ReGOD: Coarse feature f(x)
        return output

    def forward_all_heads(self, x):
        """ReGOD: logits of every head i <= cur_task through its own path (as the All mode), kept per task."""
        out = []
        for i in range(self._cur_task + 1):
            feature, _ = self.backbone(x, [i])
            out.append(self.fc(feature, i))
        return out
    def forwardnew(self, x, loraids, x_floor=None):
        output = {}
        logits = []
        dyn = getattr(self.backbone, "dynamic_split", False)
        for i in range(self._cur_task + 1):
            if i in loraids:
                if dyn:
                    k_i = self.backbone.get_task_k(i)
                    feature = self.backbone.forward_SL_dynamic(x, x_floor, i, k_i)
                else:
                    feature = self.backbone.forward_SL(x, [i])
                out = self.fc(feature, i)
                logits.append(out)
            else:
                out = torch.full((1, self.args["init_cls"]), float('-inf')).to(self._device)
                logits.append(out)
        logits = torch.cat(logits, dim=1)
        output["logits"] = logits
        return output

    def logits_from_trunk(self, H, task_id):
        """TRACE: logits of head `task_id` for trunk tokens H (blocks select..11 with that task's LoRA + gates)."""
        feature = self.backbone.forward_SL(H, [int(task_id)])
        return self.fc(feature, int(task_id))

    def extract_vector(self, x, lora_ids=None):
        lora_ids = self._cur_task if lora_ids is None else lora_ids
        if self.model_type == 'cnn':
            return self.backbone(x, lora_ids)['features']
        feature, _ = self.backbone(x, lora_ids if isinstance(lora_ids, list) else [lora_ids])
        return feature


