"""Chạy mini (CPU, ViT trọng số ngẫu nhiên, dữ liệu giả). python run_mini.py <root> '<json override>' <ntask>"""
import sys, json, logging, warnings, copy
warnings.filterwarnings("ignore")
root, over, ntask = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, root)
import os
os.chdir(root)
import timm
_orig = timm.create_model
timm.create_model = lambda *a, **k: _orig(*a, **{**k, "pretrained": False})  # không tải trọng số
import types
import timm.layers as _tl
_m = types.ModuleType("timm.models.layers.weight_init"); _m.trunc_normal_ = _tl.trunc_normal_
sys.modules["timm.models.layers.weight_init"] = _m  # shim cho timm mới (notebook Kaggle đã vá ở CELL 3)
import torch
from utils import factory
from utils.data_manager import DataManager
from trainer import _set_random

args = json.load(open("exps/GOD.json"))
args.update(dict(device=["cpu"], dataset="imageneta", dataset_root="/tmp/fake/ina", train_split="train",
                 test_split="test", init_cls=10, increment=10, init_epoch=2, epochs=2, batch_size=5,
                 hidden=300, seed=1993, alpha=0.99, m=0.4, s=64, prefix="mini", logname="mini"))
args.update(over)
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True)
_set_random(args["seed"])
dm = DataManager(args["dataset"], args["shuffle"], args["seed"], args["init_cls"], args["increment"], args)
args["nb_classes"] = dm.nb_classes
args["nb_tasks"] = dm.nb_tasks
model = factory.get_model(args["model_name"], args)
for t in range(ntask):
    logging.info("TRAINABLE {}".format(sum(p.numel() for p in model._network.parameters() if p.requires_grad)))
    model.incremental_train(dm)
    cnn, _ = model.eval_task()
    model.after_task()
    logging.info("RESULT task={} top1={} ema3={}".format(t, cnn["top1"], model.all_ema3))
