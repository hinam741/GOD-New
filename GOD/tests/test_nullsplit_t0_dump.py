"""T0 + T1. Chạy: python test_ns_model.py <root_code> <out.pt>"""
import sys, warnings
warnings.filterwarnings("ignore")
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
import torch
from easydict import EasyDict
from functools import partial
import torch.nn as nn
from backbone import Lora_vit as L

cfg = EasyDict(d_model=768, vpt_on=False, vpt_num=0, r=16, lora_alpha=1, lora_dropout=0.)
torch.manual_seed(0)
m = L.VisionTransformer(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
                        norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=0, tuning_config=cfg)
m.add_task(); m.add_task()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "lora_Bs" in n:
            p.normal_(0, 0.02)
m.startEMA()
m.eval()
x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    r = {
        "p0": m(x, [0])[0], "p1": m(x, [1])[0], "p01": m(x, [0, 1])[0],
        "ema": m(x, [], True)[0], "sl": m(x, [], True)[1],
    }
torch.save(r, out)
print("saved", out)
