#!/usr/bin/env python3
"""Inference-cost benchmark for the exported CUB Round 3 seed-1996 checkpoint (GOD native vs RetroGOD M1 gate).

Inputs: the exported bundle + manifest (the bundle embeds the frozen config / provenance / M1 maps), the prepared
historical GOD tree (``--base``, revision 4fd00af after the unchanged notebook CELL 3 patches), the original official
CUB tree (``--cub-root``) and the hash-pinned historical log ``retrogod_cub_round3_s1996.txt`` that ships next to this
script.  The script lives OUTSIDE the pinned GOD tree and imports the export driver that sits next to it.

Flow (every heavy step runs in its own fresh worker process; nothing is measured unless parity is exact):
  1. verify manifest / bundle SHA-256 / pins / source manifest / reference log / class order / official CUB split and
     file bytes (``manifest_env.json``);
  2. ``parity`` worker: strict CPU rebuild through the export driver, then per-image parity at B64 (tail included) of
     the two *deployed* paths against the real historical ``RetroMixin._rg_evaluate`` re-executed on the restored
     bundle, plus exact aggregate RTASK / RTCM against the pinned log (``parity.json``);
  3. ``latency`` worker: B64, 10 warm-ups per arm, 3 alternating 20-batch blocks (``latency_raw.json`` / ``..._summary``);
  4. ``memory-g`` and ``memory-m`` workers: one fresh process per arm (``memory_g.json`` / ``memory_m.json``).

Parity scope: the reference is the untouched historical evaluator *re-executed* on the restored bundle (a tracer confined
to that single frame reads its local ``head`` / ``cls_pred``).  The original run's per-image vectors do not exist, so no
per-image equality with the original run is claimed; the original run is only tied through the exact pinned aggregates.
"""
import argparse
import ast
import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import platform
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
DRIVER_FILE = SCRIPT_DIR / "export_cub_round3_checkpoint.py"
REFERENCE_LOG_DEFAULT = SCRIPT_DIR / "retrogod_cub_round3_s1996.txt"
FORMAT = "retrogod-cub-round3-benchmark/1"
PROTOCOL = dict(batch_size=64, warmup=10, blocks=3, block_batches=20)     # locked; only tests may override
SPEC = dict(n_classes=200, n_images=11788, n_train=5994, n_test=5794)
ARMS = {"G": "r0", "M": "m1gate"}                                          # deployed arm -> pinned log arm
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
TOKEN_ENV = "BENCH_RUN_TOKEN"
WORKERS = ("parity", "latency", "memory-g", "memory-m")
PARITY_SCOPE = ("per-image: deployed paths vs the untouched historical _rg_evaluate re-executed on the restored bundle; "
                "aggregate: exact per-task RTASK counts and RTCM vs the pinned original log. No per-image equality "
                "with the original run is claimed (those vectors are unavailable).")
EVAL_MARKER = "ok_tp = head == tg_task"      # first statement after `cls_pred` is final inside _rg_evaluate


# ----------------------------------------------------------------------------- driver / small helpers
def load_driver():
    name = "export_cub_round3_checkpoint"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, DRIVER_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dump_json(path, obj):
    with open(path, "x", encoding="utf-8") as handle:             # never overwrite a result
        json.dump(obj, handle, indent=2, sort_keys=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def log(message):
    print(f"[BENCH] {message}", flush=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mean_sd(values):
    values = [float(v) for v in values]
    return dict(mean=statistics.fmean(values), sd=statistics.stdev(values) if len(values) > 1 else None, n=len(values))


class Context:
    """Parsed arguments plus the (test-only) overrides, with every path resolved before the historical import chdirs."""

    def __init__(self, args):
        self.args = args
        self.drv = load_driver()
        self.base = Path(args.base).resolve()
        self.bundle = Path(args.bundle).resolve()
        self.manifest = Path(args.manifest).resolve()
        self.cub_root = Path(args.cub_root).resolve()
        self.out = Path(args.out).resolve()
        self.reference_log = Path(args.reference_log).resolve() if args.reference_log else REFERENCE_LOG_DEFAULT
        self.overrides_file = Path(args.test_overrides).resolve() if args.test_overrides else None
        self.pins, self.spec, self.protocol = dict(self.drv.PINS), dict(SPEC), dict(PROTOCOL)
        self.supported = self.overrides_file is None
        if self.overrides_file is not None:
            over = read_json(self.overrides_file)
            self.pins.update(over.get("pins", {}))
            self.pins["totals"] = {k: tuple(v) for k, v in self.pins["totals"].items()}
            self.spec.update(over.get("spec", {}))
            self.protocol.update(over.get("protocol", {}))
        self.overrides_sha256 = self.drv.sha256_file(self.overrides_file) if self.overrides_file else None
        self.device = torch.device(args.device)
        if args.worker is not None and args.parity_only:
            raise RuntimeError("workers must not be given --parity-only (the orchestrator records the run mode)")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        if args.worker is None and self.device.type != "cuda" and self.supported and not args.parity_only:
            raise RuntimeError("the supported benchmark needs CUDA; use --parity-only for a CPU parity check")


# ----------------------------------------------------------------------------- bundle / provenance
def load_verified_bundle(ctx, expect_sha=None):
    drv, pins = ctx.drv, ctx.pins
    manifest = read_json(ctx.manifest)
    if manifest.get("format") != drv.FORMAT:
        raise RuntimeError("unknown manifest format")
    if ctx.bundle.stat().st_size != manifest["bundle_bytes"]:
        raise RuntimeError("bundle size differs from its manifest")
    sha = drv.sha256_file(ctx.bundle)
    if sha != manifest["bundle_sha256"] or (expect_sha is not None and sha != expect_sha):
        raise RuntimeError("bundle SHA-256 differs from its manifest")
    bundle = torch.load(ctx.bundle, map_location="cpu", weights_only=True)   # native torch container, any extension
    if bundle.get("format") != drv.FORMAT:
        raise RuntimeError("unknown bundle format")
    wanted = {k: pins[k] for k in ("revision", "source_sha256", "checkpoint_sha256", "reference_log_sha256")}
    if bundle["pins"] != wanted or manifest["pins"] != wanted:
        raise RuntimeError("bundle/manifest pins differ from the pinned revision, source, backbone or reference log")
    if bundle["digests"] != manifest["digests"] or drv.state_digest(bundle["network_state"]) != bundle["digests"]["network_state"]:
        raise RuntimeError("network state digest mismatch")
    return bundle, manifest, sha


def _loads_pinned_checkpoint(lora_file, path):
    """True iff the patched Lora_vit.py calls load_checkpoint(<model>, "<path>", ...) with exactly this literal path."""
    tree = ast.parse(Path(lora_file).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and len(node.args) >= 2 and getattr(node.func, "id", getattr(node.func, "attr", None)) == "load_checkpoint"
                and isinstance(node.args[1], ast.Constant) and node.args[1].value == path):
            return True
    return False


def check_provenance(ctx, bundle):
    """Config / provenance are the ones embedded in the bundle; they must match the pins and the pinned reference log."""
    drv, pins = ctx.drv, ctx.pins
    base = ctx.base
    if not (base / "main.py").is_file() or not (base / "utils" / "retro_learner.py").is_file():
        raise RuntimeError(f"{base} is not a GOD tree")
    marker = base / "REVISION"
    if marker.is_file() and marker.read_text().strip() != pins["revision"]:
        raise RuntimeError("REVISION file differs from the pinned historical revision")
    source = drv.source_manifest_sha256(base)
    if source != pins["source_sha256"]:
        raise RuntimeError(f"source manifest {source} != pinned {pins['source_sha256']} (LF line endings, CELL 3 patches, "
                           "original weights path required)")
    if drv.sha256_file(ctx.reference_log) != pins["reference_log_sha256"]:
        raise RuntimeError("reference log SHA-256 differs from the pinned raw log")
    text = ctx.reference_log.read_text(encoding="utf-8", errors="replace")
    meta = drv.parse_reference_meta(text)
    cfg, prov = bundle["config"], bundle["provenance"]
    if prov != cfg.get("rg_provenance"):
        raise RuntimeError("bundle provenance differs from the config's rg_provenance")
    full = prov.get("full_config", {})
    checks = {
        "seed": cfg.get("seed") == [pins["seed"]] and prov.get("seed") == pins["seed"],
        "dataset": cfg.get("dataset") == "cub" and prov.get("dataset") == "cub",
        "round3 flags": cfg.get("rg_round3") is True and cfg.get("retro") is True and cfg.get("rg_score_only") is True,
        "tasks/mode": prov.get("tasks") == pins["nb_tasks"] and prov.get("mode") == "All"
                      and prov.get("tier") == "paper" and prov.get("checkpoint_variant") == "in1k",
        "full_config == config": full == {k: v for k, v in cfg.items() if k != "rg_provenance"},
        "provenance source": prov.get("source_sha256") == pins["source_sha256"],
        "provenance checkpoint": prov.get("checkpoint_sha256") == pins["checkpoint_sha256"],
        "split": prov.get("data_inputs", {}).get("split") == "official",
        "test count": sum(prov.get("data_inputs", {}).get("test_class_counts", [])) == pins["n_test"],
        "reference full_config": full == meta["provenance"]["full_config"],
        "reference provenance": all(prov.get(k) == meta["provenance"].get(k)
                                    for k in set(prov) | set(meta["provenance"]) if k != "code_input"),
    }
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        raise RuntimeError(f"embedded config/provenance differs from the frozen CUB Round 3 seed-1996 run: {bad}")
    order = np.random.RandomState(pins["seed"]).permutation(ctx.spec["n_classes"]).tolist()
    cm = bundle["class_metadata"]
    if (order != meta["class_order"] or order != cm["class_order"]
            or hashlib.sha256(json.dumps(order).encode()).hexdigest() != prov.get("class_order_sha256")
            or cm["test_counts"] != meta["test_counts"] or cm["train_counts"] != meta["train_counts"]):
        raise RuntimeError("class order / class counts differ from the reference run")
    if len(cm["task_sizes"]) != pins["nb_tasks"] or sum(cm["task_sizes"]) != ctx.spec["n_classes"]:
        raise RuntimeError("task sizes differ from the pinned task layout")
    checkpoint = Path(prov["checkpoint"])
    if not _loads_pinned_checkpoint(base / "backbone" / "Lora_vit.py", prov["checkpoint"]):
        raise RuntimeError("the patched backbone/Lora_vit.py does not load the pinned checkpoint path "
                           f"{prov['checkpoint']} (CELL 3 patch missing or different)")
    if not checkpoint.is_file():
        raise RuntimeError(f"pinned pretrained backbone file is missing at {checkpoint}: the patched Lora_vit.py loads it "
                           "on every network construction, so the rebuild cannot start without it")
    checkpoint_sha = drv.sha256_file(checkpoint)
    if checkpoint_sha != pins["checkpoint_sha256"]:
        raise RuntimeError("backbone checkpoint SHA-256 differs from the frozen in1k checkpoint")
    expected = drv.parse_counts(text.splitlines(), pins["nb_tasks"] - 1, pins["nb_tasks"])
    drv.check_totals(expected, pins, "reference log")
    return dict(source_sha256=source, pretrained_loader=dict(
        file=str(checkpoint), sha256=checkpoint_sha, loaded_by="backbone/Lora_vit.py load_checkpoint(checkpoint_model, <path>)",
        note="loaded on every network construction, then replaced by the exact bundle weights (strict)")), meta, expected, order


def restore(ctx, bundle, with_m1):
    """Strict CPU rebuild through the export driver (+ digest/topology checks as in its verifier)."""
    drv = ctx.drv
    net = drv.rebuild_network(bundle, ctx.base)
    if drv.state_digest(dict(net.state_dict())) != bundle["digests"]["network_state"]:
        raise RuntimeError("reloaded network differs from the saved state")
    if drv.capture_topology(net) != bundle["topology"]:
        raise RuntimeError("reloaded topology differs from the saved topology")
    n = bundle["topology"]["n_lora"]
    coefficients = bundle["m1"]["coefficients"]
    if sorted(coefficients, key=int) != [str(j) for j in range(n)]:
        raise RuntimeError("M1 coefficients have the wrong head count")
    if not all(len(c) == 2 and all(v == v and abs(v) != float("inf") for v in c) for c in coefficients.values()):
        raise RuntimeError("non-finite M1 coefficient")
    maps = None
    if with_m1:
        maps = drv.rebuild_m1_maps(bundle, net)
        flat = {f"{j}.{k}": v for j, m in maps.items() for k, v in m.state_dict().items()}
        if len(maps) != n - 1 or drv.state_digest(flat) != bundle["digests"]["m1_maps"]:
            raise RuntimeError("reloaded M1 maps differ")
    coeffs = {int(j): (float(a), float(b)) for j, (a, b) in coefficients.items()}
    return net, maps, coeffs


def apply_precision(env):
    """FP32 settings taken from the manifest/bundle environment; returns what was requested and what is active."""
    torch.backends.cuda.matmul.allow_tf32 = bool(env["tf32_matmul"])
    torch.backends.cudnn.allow_tf32 = bool(env["tf32_cudnn"])
    torch.set_float32_matmul_precision(env["float32_matmul_precision"])
    torch.backends.cudnn.deterministic = bool(env["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(env["cudnn_benchmark"])
    keys = ("tf32_matmul", "tf32_cudnn", "float32_matmul_precision", "cudnn_deterministic", "cudnn_benchmark")
    active = dict(tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
                  float32_matmul_precision=str(torch.get_float32_matmul_precision()),
                  cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                  cudnn_benchmark=bool(torch.backends.cudnn.benchmark))
    return dict(requested={k: env[k] for k in keys}, active=active, dtype="float32", mode="eval + inference_mode")


def run_environment(ctx, device):
    env = ctx.drv.environment()
    env["device"] = str(device)
    env["platform_node_python"] = platform.python_version()
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env["gpu_properties"] = dict(name=props.name, total_memory=int(props.total_memory), major=int(props.major),
                                     minor=int(props.minor), multi_processor_count=int(props.multi_processor_count))
    env["script_sha256"] = ctx.drv.sha256_file(Path(__file__).resolve())
    env["driver_sha256"] = ctx.drv.sha256_file(DRIVER_FILE)
    return env


# ----------------------------------------------------------------------------- official CUB data
def _read_index(path):
    records = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, value = line.split()
        key = int(key)
        if key in records:
            raise ValueError(f"Duplicate CUB image ID {key} in {path}")
        records[key] = value
    return records


def load_cub_index(root, spec):
    root = Path(root)
    if not (root / "images.txt").is_file() and (root / "CUB_200_2011" / "images.txt").is_file():
        root = root / "CUB_200_2011"
    images, split = _read_index(root / "images.txt"), _read_index(root / "train_test_split.txt")
    if (images.keys() != split.keys() or set(images) != set(range(1, spec["n_images"] + 1))
            or len(set(images.values())) != len(images) or set(split.values()) != {"0", "1"}):
        raise ValueError("Invalid official CUB image IDs, relative paths or split flags")
    expected = {"train": {}, "test": {}}                 # relative path -> official image id
    for key, rel in images.items():
        path = PurePosixPath(rel)
        if (path.is_absolute() or len(path.parts) != 2 or ".." in path.parts or path.as_posix() != rel
                or path.suffix.lower() not in IMAGE_EXTENSIONS):
            raise ValueError(f"Invalid CUB image path: {rel}")
        expected["train" if split[key] == "1" else "test"][rel] = key
    classes = sorted({PurePosixPath(rel).parts[0] for rel in images.values()})
    if len(classes) != spec["n_classes"] or (len(expected["train"]), len(expected["test"])) != (spec["n_train"], spec["n_test"]):
        raise ValueError("Official CUB class count or train/test split size differs from the pinned layout")
    return root, expected, classes


def verify_cub(ctx, bundle):
    """Official split + image bytes against the provenance hashes (same recipes as the notebook's prepare step)."""
    drv = ctx.drv
    root, expected, classes = load_cub_index(ctx.cub_root, ctx.spec)
    recorded = bundle["provenance"]["data_inputs"]
    from collections import Counter
    manifest, counts = [], {}
    for name in ("train", "test"):
        per_class = Counter(PurePosixPath(rel).parts[0] for rel in expected[name])
        counts[name] = [per_class[c] for c in classes]
        for rel in sorted(expected[name]):
            manifest.append((name, rel, drv.sha256_file(root / "images" / rel)))
    found = dict(images_sha256=drv.sha256_file(root / "images.txt"), split_sha256=drv.sha256_file(root / "train_test_split.txt"),
                 file_manifest_sha256=hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
                 train_class_counts=counts["train"], test_class_counts=counts["test"])
    bad = [k for k, v in found.items() if recorded.get(k) != v]
    if bad:
        raise RuntimeError(f"official CUB data differs from the pinned run inputs: {bad}")
    return dict(root=str(root), **{k: v for k, v in found.items() if k.endswith("_sha256")})


def ordered_test_samples(ctx, order):
    """Test samples in the historical order: DataManager.get_dataset selects class by class (new label order),
    keeping the ImageFolder (sorted class dir, sorted file name) order inside each class."""
    root, expected, classes = load_cub_index(ctx.cub_root, ctx.spec)
    cidx = {c: i for i, c in enumerate(classes)}
    inverse = {c: i for i, c in enumerate(order)}        # _map_new_class_index: order.index(x)
    items = sorted((cidx[PurePosixPath(rel).parts[0]], PurePosixPath(rel).parts[1], rel, iid)
                   for rel, iid in expected["test"].items())
    items.sort(key=lambda it: inverse[it[0]])            # stable: keeps ImageFolder order inside a class
    rels = [it[2] for it in items]
    labels = np.array([inverse[it[0]] for it in items], dtype=np.int64)
    ids = [it[3] for it in items]
    return root, rels, labels, ids


def make_loader(root, rels, labels, batch_size, num_workers, limit=None):
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms
    from utils.data import CUB                         # historical tree (imported after the driver's path setup)
    from utils.data_manager import DummyDataset
    trsf = transforms.Compose([*CUB.test_trsf, *CUB.common_trsf])
    dataset = DummyDataset([str(Path(root) / "images" / r) for r in rels], labels, trsf, True)
    if limit is not None:
        dataset = Subset(dataset, range(limit))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


# ----------------------------------------------------------------------------- run binding
def run_signature(ctx):
    """Everything a worker must share with the verifying orchestrator before it may consume or produce results."""
    drv = ctx.drv
    return dict(device=str(ctx.device), supported=ctx.supported, protocol=ctx.protocol, spec=ctx.spec,
                overrides_sha256=ctx.overrides_sha256, script_sha256=drv.sha256_file(Path(__file__).resolve()),
                driver_sha256=drv.sha256_file(DRIVER_FILE), source_sha256=drv.source_manifest_sha256(ctx.base),
                reference_log_sha256=drv.sha256_file(ctx.reference_log), manifest_sha256=drv.sha256_file(ctx.manifest),
                pins=json.loads(json.dumps(ctx.pins, sort_keys=True)))


def bind_worker(ctx, name):
    """A worker only runs for the orchestrator that created this output directory in this very run."""
    token = os.environ.get(TOKEN_ENV)
    if not token:
        raise RuntimeError("workers can only be launched by the benchmark orchestrator (no run token)")
    info = read_json(ctx.out / "manifest_env.json")
    run = info.get("run") or {}
    if hashlib.sha256(token.encode()).hexdigest() != run.get("token_sha256"):
        raise RuntimeError("run token does not belong to this output directory (stale or foreign run)")
    if run_signature(ctx) != run["signature"]:
        raise RuntimeError("worker arguments, device, protocol, support status, source or pins differ from the verified run")
    if name != "parity" and run["parity_only"]:
        raise RuntimeError("this run was started with --parity-only; measurement is not allowed")
    if name != "parity" and ctx.device.type != "cuda" and ctx.supported:
        raise RuntimeError("the supported benchmark needs CUDA")
    return info, hashlib.sha256(token.encode()).hexdigest()


ENV_KEYS = ("python", "torch", "numpy", "timm", "cuda", "cudnn", "gpu", "nvidia_smi", "device")


def check_parity_binding(ctx, info, token_sha, bundle_sha, precision):
    parity = read_json(ctx.out / "parity.json")
    env = run_environment(ctx, ctx.device)
    checks = {
        "passed": parity.get("passed") is True,
        "same run token": parity.get("run_token_sha256") == token_sha,
        "same signature": parity.get("signature") == info["run"]["signature"],
        "same bundle": parity.get("bundle_sha256") == bundle_sha,
        "same test order": parity.get("test_order_sha256") == info["data"]["test_order_sha256"],
        "same device/support/protocol": (parity.get("device"), parity.get("supported_measurement"), parity.get("protocol"))
                                        == (str(ctx.device), ctx.supported, ctx.protocol),
        "same precision": parity.get("precision") == precision,
        "same environment": {k: parity["environment"].get(k) for k in ENV_KEYS} == {k: env.get(k) for k in ENV_KEYS},
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise RuntimeError(f"refusing to measure: parity did not pass for this run/environment ({bad})")


# ----------------------------------------------------------------------------- deployed paths
class Runtime:
    """Only the state each arm needs: the native network (backbone + fc) and, for M1, nine refit maps + coefficients."""

    def __init__(self, net, device, sizes, maps=None, coeffs=None):
        net.simple_fc = None                           # ArcFace head is training-only; not used by either arm
        self.net = net.to(device).eval()
        self.device = device
        self.sizes = list(sizes)
        self.n = len(self.sizes)
        self.cur_task = int(net._cur_task)
        if self.cur_task != self.n - 1:
            raise RuntimeError("network task count differs from the task layout")
        self.starts = torch.tensor(np.concatenate([[0], np.cumsum(self.sizes)[:-1]]), dtype=torch.long, device=device)
        self.maps = {j: m.to(device).eval() for j, m in (maps or {}).items()}
        self.coeffs = coeffs

    # --- G: native GOD, All -> topk(5)[:, 0] over the concatenated logits of all heads
    def native_logits(self, x):
        return self.net(x, self.cur_task)["logits"]

    @staticmethod
    def top1(logits):
        return torch.topk(logits, k=5, dim=1, largest=True, sorted=True)[1][:, 0]

    def g(self, x):
        return self.top1(self.native_logits(x))

    def head_of(self, cls):
        return torch.bucketize(cls, self.starts[1:], right=True)

    # --- M: native gate + calibrated old refits, original within-head class; features reused only inside the call
    @staticmethod
    def _head(fc, hidden, mapping, etf):
        x = mapping(hidden)
        x = x / torch.norm(x, p=2, dim=1, keepdim=True)
        return F.linear(x, etf) / 0.1                   # same operations as utils.retro.head_logits after hidden_layer

    def m(self, x):
        net, t = self.net, self.n - 1
        bb, fc = net.backbone, net.fc
        etf = F.normalize(fc.etf_vec.T, p=2, dim=1)
        gate, within, refit = [], [], []
        for j in range(self.n):
            feature, _ = bb(x, [j])
            hidden = fc.hidden_layer(feature.float())
            valid = self.sizes[j]
            mx, am = self._head(fc, hidden, fc.mapping_layer[j], etf)[:, :valid].max(1)
            gate.append(mx)
            within.append(am)
            if j < t:
                old = self._head(fc, hidden, self.maps[j], etf)[:, :valid].max(1)[0]
                a, b = self.coeffs[j]
                refit.append(a * old + b)
        route = torch.stack(gate, 1).argmax(1)
        head = torch.where(route == t, t, torch.stack(refit, 1).argmax(1)) if t > 0 else route
        cls = self.starts[head] + torch.stack(within, 1).gather(1, head[:, None]).squeeze(1)
        return head, cls

    def m_cls(self, x):
        return self.m(x)[1]


# ----------------------------------------------------------------------------- historical reference
class EvalTrace:
    """sys.settrace confined to the frame of RetroMixin._rg_evaluate: reads its local head / cls_pred once per variant."""

    def __init__(self, function):
        lines, first = inspect.getsourcelines(function)
        hits = [first + i for i, line in enumerate(lines) if line.strip() == EVAL_MARKER]
        if len(hits) != 1:
            raise RuntimeError("historical _rg_evaluate does not contain the expected capture point")
        self.code, self.line = function.__code__, hits[0]
        self.captured, self.events = {}, 0

    def _global(self, frame, event, arg):
        return self._local if event == "call" and frame.f_code is self.code else None

    def _local(self, frame, event, arg):
        if event == "line":
            self.events += 1
            if frame.f_lineno == self.line:
                loc = frame.f_locals
                v = loc["v"]
                if v in self.captured:
                    raise RuntimeError(f"variant {v} captured twice")
                self.captured[v] = (np.array(loc["head"], copy=True), np.array(loc["cls_pred"], copy=True))
        return self._local

    def run(self, call):
        sys.settrace(self._global)
        try:
            return call()
        finally:
            sys.settrace(None)


def counts_from(head, cls, labels, sizes):
    task_of = np.repeat(np.arange(len(sizes)), sizes)[labels]
    tasks, rtcm = [], []
    for u in range(len(sizes)):
        mask = task_of == u
        tasks.append((int((cls[mask] == labels[mask]).sum()), int((head[mask] == u).sum()), int(mask.sum())))
        rtcm.append(np.bincount(head[mask], minlength=len(sizes)).tolist())
    return {"tasks": tasks, "rtcm": rtcm}


def run_reference(ctx, rt, loader, labels):
    """Re-execute the untouched historical evaluator on the restored bundle; returns arrays + its own logged RTCM."""
    import utils.retro_learner as retro_learner
    drv, n = ctx.drv, rt.n
    t = n - 1
    fc = rt.net.fc
    maps = {"r0": {j: fc.mapping_layer[j] for j in range(n)}, "m1": {**rt.maps, t: fc.mapping_layer[t]}}
    calib = {"r0": None, "m1": {j: rt.coeffs[j] for j in range(n)}}
    dummy = SimpleNamespace(
        _network=rt.net, _device=rt.device, test_loader=loader, _rg_round1=True, _rg_round3=False, args={},
        data_manager=SimpleNamespace(get_task_size=lambda u: rt.sizes[u], nb_tasks=n))
    function = retro_learner.RetroMixin._rg_evaluate
    tracer = EvalTrace(function)
    handler, root = drv._LineCapture(), logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    start = time.perf_counter()
    try:
        rt.net.eval()
        with torch.no_grad():                             # the historical caller runs it under net.eval() + no_grad
            tracer.run(lambda: function(dummy, t, ["r0", "m1gate"], maps, calib))
    finally:
        root.removeHandler(handler)
        root.setLevel(level)
    seconds = time.perf_counter() - start
    if sorted(tracer.captured) != ["m1gate", "r0"]:
        raise RuntimeError("tracer did not capture both variants")
    logged = {arm: {} for arm in ("r0", "m1gate")}
    for line in handler.lines:
        m = drv._RTCM.search(line.rstrip("\n"))
        if m and int(m[1]) == t and m[2] in logged:
            logged[m[2]][int(m[3])] = [int(v) for v in m[4].split()]
    logged = {a: [rows[u] for u in sorted(rows)] for a, rows in logged.items()}
    return tracer.captured, logged, dict(seconds=seconds, trace_line_events=tracer.events,
                                         evaluator_source_sha256=hashlib.sha256(
                                             inspect.getsource(function).encode()).hexdigest())


# ----------------------------------------------------------------------------- parity worker
def _first(mask, ids, limit=20):
    return [int(ids[i]) for i in np.flatnonzero(mask)[:limit]]


def compare_arrays(name, deployed, reference, ids):
    head_bad = deployed[0] != reference[0]
    cls_bad = deployed[1] != reference[1]
    return dict(name=name, head_mismatches=int(head_bad.sum()), class_mismatches=int(cls_bad.sum()),
                first_mismatching_image_ids=_first(head_bad | cls_bad, ids))


def run_parity(ctx):
    info, token_sha = bind_worker(ctx, "parity")
    bundle, manifest, bundle_sha = load_verified_bundle(ctx, info["bundle_sha256"])
    precision = apply_precision(bundle["environment"])
    prov_info, meta, expected, order = check_provenance(ctx, bundle)
    net, maps, coeffs = restore(ctx, bundle, with_m1=True)
    log("strict CPU rebuild through the export driver passed")
    sizes = bundle["class_metadata"]["task_sizes"]
    root, rels, labels, ids = ordered_test_samples(ctx, order)
    order_sha = hashlib.sha256(json.dumps(rels).encode()).hexdigest()
    if order_sha != read_json(ctx.out / "manifest_env.json")["data"]["test_order_sha256"]:
        raise RuntimeError("test order differs from the verified one")
    rt = Runtime(net, ctx.device, sizes, maps, coeffs)
    del bundle
    gc.collect()
    bs = ctx.protocol["batch_size"]
    loader = make_loader(root, rels, labels, bs, ctx.args.num_workers)
    outs = {k: [] for k in ("g_cls", "g_head", "m_head", "m_cls", "g_tie")}
    batch_sizes, seen = [], 0
    with torch.inference_mode():
        for _, x, y in loader:
            if not np.array_equal(y.numpy(), labels[seen:seen + len(y)]):
                raise RuntimeError("loader labels differ from the verified order")
            seen += len(y)
            batch_sizes.append(len(y))
            x = x.to(ctx.device)
            logits = rt.native_logits(x)
            g_cls = rt.top1(logits)
            outs["g_tie"].append(((logits == logits.max(1, keepdim=True).values).sum(1) > 1).cpu().numpy())
            head, cls = rt.m(x)
            outs["g_cls"].append(g_cls.cpu().numpy())
            outs["g_head"].append(rt.head_of(g_cls).cpu().numpy())
            outs["m_head"].append(head.cpu().numpy())
            outs["m_cls"].append(cls.cpu().numpy())
    outs = {k: np.concatenate(v) for k, v in outs.items()}
    log(f"deployed paths done: {seen} images, {len(batch_sizes)} batches of {bs} (tail {batch_sizes[-1]})")
    loader = make_loader(root, rels, labels, bs, ctx.args.num_workers)
    captured, logged, ref_info = run_reference(ctx, rt, loader, labels)
    log(f"historical _rg_evaluate re-executed in {ref_info['seconds']:.1f}s ({ref_info['trace_line_events']} traced line events)")
    ref = {"r0": captured["r0"], "m1gate": captured["m1gate"]}
    deployed_counts = {"r0": counts_from(outs["g_head"], outs["g_cls"], labels, sizes),
                       "m1gate": counts_from(outs["m_head"], outs["m_cls"], labels, sizes)}
    reference_counts = {a: counts_from(ref[a][0], ref[a][1], labels, sizes) for a in ref}
    failures = []
    pair = {"G_vs_r0": compare_arrays("G (native topk(5)[:,0]) vs historical r0 nested argmax",
                                      (outs["g_head"], outs["g_cls"]), ref["r0"], ids),
            "M_vs_m1gate": compare_arrays("M (deployed) vs historical m1gate",
                                          (outs["m_head"], outs["m_cls"]), ref["m1gate"], ids)}
    pair["G_vs_r0"]["exact_top_ties_in_deployed_logits"] = int(outs["g_tie"].sum())
    pair["G_vs_r0"]["conflicting_images_with_exact_tie"] = int((outs["g_tie"] & ((outs["g_cls"] != ref["r0"][1]) | (
        outs["g_head"] != ref["r0"][0]))).sum())
    for key, entry in pair.items():
        if entry["head_mismatches"] or entry["class_mismatches"]:
            failures.append(f"{key}: {entry['head_mismatches']} head / {entry['class_mismatches']} class mismatches")
    trace_ok = {a: [list(map(int, r)) for r in logged[a]] == reference_counts[a]["rtcm"] for a in ref}
    for a, ok in trace_ok.items():
        if not ok:
            failures.append(f"traced head of {a} disagrees with the evaluator's own logged RTCM (instrumentation)")
    d_diffs = ctx.drv.compare_counts(expected, deployed_counts)
    r_diffs = ctx.drv.compare_counts(expected, reference_counts)
    failures += [f"deployed vs pinned log: {d}" for d in d_diffs[:10]] + [f"reference vs pinned log: {d}" for d in r_diffs[:10]]
    result = dict(
        format=FORMAT, scope=PARITY_SCOPE, passed=not failures, failures=failures, device=str(ctx.device),
        batch_size=bs, n_images=int(seen), n_batches=len(batch_sizes), last_batch_size=int(batch_sizes[-1]),
        full_batches=int(sum(1 for b in batch_sizes if b == bs)), test_order_sha256=order_sha, per_image=pair,
        aggregate=dict(deployed_vs_pinned_log_differences=d_diffs, reference_vs_pinned_log_differences=r_diffs,
                       evaluator_logged_rtcm_equals_traced=trace_ok, deployed_counts=deployed_counts),
        reference=dict(kind="untouched historical RetroMixin._rg_evaluate re-executed on the restored bundle; "
                           "sys.settrace confined to that frame (one pass over the loader, no per-batch legacy computation)",
                       **ref_info, original_run_per_image_vectors="unavailable; no per-image equality with the original run claimed"),
        provenance=prov_info, precision=precision, environment=run_environment(ctx, ctx.device),
        supported_measurement=ctx.supported, protocol=ctx.protocol, run_token_sha256=token_sha,
        signature=info["run"]["signature"], bundle_sha256=bundle_sha, parity_only_run=info["run"]["parity_only"])
    np.savez_compressed(ctx.out / "parity_predictions.npz", image_ids=np.array(ids), labels=labels,
                        g_head=outs["g_head"], g_cls=outs["g_cls"], m_head=outs["m_head"], m_cls=outs["m_cls"],
                        ref_r0_head=ref["r0"][0], ref_r0_cls=ref["r0"][1], ref_m1gate_head=ref["m1gate"][0],
                        ref_m1gate_cls=ref["m1gate"][1])
    dump_json(ctx.out / "parity.json", result)
    log("parity " + ("PASSED" if result["passed"] else "FAILED: " + "; ".join(failures[:3])))
    return 0 if result["passed"] else 2


# ----------------------------------------------------------------------------- latency worker
def timed_blocks(arms, batches, protocol, device, sync_fn=sync, clock=time.perf_counter):
    """arms: {"G": fn, "M": fn}; fn(x) returns the top-1 class tensor on `device`.  Pure of I/O, injectable for tests."""
    warm = {}
    for arm in ("G", "M"):
        warm[arm] = []
        for i in range(protocol["warmup"]):
            sync_fn(device)
            t0 = clock()
            out = arms[arm](batches[i])
            sync_fn(device)
            warm[arm].append(clock() - t0)
    blocks = []
    for k in range(protocol["blocks"]):
        first = protocol["warmup"] + k * protocol["block_batches"]
        order = ("G", "M") if k % 2 == 0 else ("M", "G")
        entry = dict(index=k, order=list(order), batch_indices=list(range(first, first + protocol["block_batches"])))
        for arm in order:
            seconds = []
            for i in entry["batch_indices"]:
                sync_fn(device)
                t0 = clock()
                out = arms[arm](batches[i])
                sync_fn(device)
                seconds.append(clock() - t0)
                if out.device.type != device.type or out.dtype != torch.long or out.shape != (batches[i].shape[0],):
                    raise RuntimeError("arm did not return the per-image top-1 class on the device")
            entry[f"{arm}_seconds"] = seconds
        blocks.append(entry)
    return dict(warmup_seconds=warm, blocks=blocks)


def summarize_latency(raw, batch_size):
    per = {"G": {"ms_per_batch": [], "images_per_s": []}, "M": {"ms_per_batch": [], "images_per_s": []}}
    paired = []
    for block in raw["blocks"]:
        row = {"block": block["index"], "order": block["order"]}
        for arm in ("G", "M"):
            seconds = block[f"{arm}_seconds"]
            ms = 1000 * statistics.fmean(seconds)
            ips = batch_size * len(seconds) / sum(seconds)
            per[arm]["ms_per_batch"].append(ms)
            per[arm]["images_per_s"].append(ips)
            row[f"{arm}_ms_per_batch"], row[f"{arm}_images_per_s"] = ms, ips
        row["M_minus_G_ms_per_batch"] = row["M_ms_per_batch"] - row["G_ms_per_batch"]
        row["M_over_G_ms_per_batch"] = row["M_ms_per_batch"] / row["G_ms_per_batch"]
        paired.append(row)
    return dict(
        arms={arm: dict(ms_per_batch_by_block=v["ms_per_batch"], images_per_s_by_block=v["images_per_s"],
                        ms_per_batch=mean_sd(v["ms_per_batch"]), images_per_s=mean_sd(v["images_per_s"]))
              for arm, v in per.items()},
        paired_blocks=paired,
        paired_summary=dict(M_minus_G_ms_per_batch=mean_sd([r["M_minus_G_ms_per_batch"] for r in paired]),
                            M_over_G_ms_per_batch=mean_sd([r["M_over_G_ms_per_batch"] for r in paired])),
        sd_note="sample standard deviation (n-1) across the technical repeats (blocks); no validity threshold applied")


def _worker_runtime(ctx, with_m1, name):
    info, token_sha = bind_worker(ctx, name)
    bundle, manifest, bundle_sha = load_verified_bundle(ctx, info["bundle_sha256"])
    precision = apply_precision(bundle["environment"])
    check_parity_binding(ctx, info, token_sha, bundle_sha, precision)
    net, maps, coeffs = restore(ctx, bundle, with_m1)
    sizes = bundle["class_metadata"]["task_sizes"]
    order = bundle["class_metadata"]["class_order"]
    del bundle
    gc.collect()
    root, rels, labels, ids = ordered_test_samples(ctx, order)
    if hashlib.sha256(json.dumps(rels).encode()).hexdigest() != info["data"]["test_order_sha256"]:
        raise RuntimeError("test order differs from the verified one")
    return net, maps, coeffs, sizes, (root, rels, labels), precision


def run_latency(ctx):
    net, maps, coeffs, sizes, (root, rels, labels), precision = _worker_runtime(ctx, True, "latency")
    p = ctx.protocol
    need = p["warmup"] + p["blocks"] * p["block_batches"]
    if need * p["batch_size"] > len(rels):
        raise RuntimeError("not enough full batches for the locked protocol")
    loader = make_loader(root, rels, labels, p["batch_size"], ctx.args.num_workers, limit=need * p["batch_size"])
    rt = Runtime(net, ctx.device, sizes, maps, coeffs)
    batches = [x.to(ctx.device) for _, x, _ in loader]            # resident before timing; H2D never timed
    sync(ctx.device)
    if len(batches) != need or any(b.shape[0] != p["batch_size"] for b in batches):
        raise RuntimeError("expected only full batches")
    with torch.inference_mode():
        raw = timed_blocks({"G": rt.g, "M": rt.m_cls}, batches, p, ctx.device)
    raw.update(protocol=p, device=str(ctx.device), precision=precision, environment=run_environment(ctx, ctx.device),
               supported_measurement=ctx.supported,
               scope="wall time from device-resident input tensor to device top-1; excludes file I/O, transforms, H2D, D2H; "
                     "not end-to-end latency from raw images",
               images_per_batch=p["batch_size"])
    dump_json(ctx.out / "latency_raw.json", raw)
    dump_json(ctx.out / "latency_summary.json", dict(protocol=p, supported_measurement=ctx.supported,
                                                    **summarize_latency(raw, p["batch_size"])))
    log("latency done")
    return 0


# ----------------------------------------------------------------------------- memory workers
def run_memory(ctx, arm):
    net, maps, coeffs, sizes, (root, rels, labels), precision = _worker_runtime(ctx, arm == "M", "memory-g" if arm == "G" else "memory-m")
    p = ctx.protocol
    loader = make_loader(root, rels, labels, p["batch_size"], ctx.args.num_workers, limit=p["batch_size"])
    cpu_batch = next(iter(loader))[1]
    dev = ctx.device
    cuda = dev.type == "cuda"
    rt = Runtime(net, dev, sizes, maps, coeffs)
    fn = rt.g if arm == "G" else rt.m_cls
    mib = lambda v: None if v is None else v / 2 ** 20
    get = lambda f: f(dev) if cuda else None
    sync(dev)
    resident = get(torch.cuda.memory_allocated)
    with torch.inference_mode():
        warm = cpu_batch.to(dev)
        for _ in range(3):
            out = fn(warm)
        sync(dev)
        del warm, out
        if cuda:
            torch.cuda.empty_cache()
        before_input = get(torch.cuda.memory_allocated)
        x = cpu_batch.to(dev)
        sync(dev)
        baseline = get(torch.cuda.memory_allocated)
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        out = fn(x)
        sync(dev)
        peak = get(torch.cuda.max_memory_allocated)
        reserved = get(torch.cuda.max_memory_reserved)
    state_bytes = sum(t.numel() * t.element_size() for t in [*rt.net.parameters(), *rt.net.buffers(),
                                                              *(q for m in rt.maps.values() for q in m.state_dict().values())])
    result = dict(
        arm=arm, supported_measurement=ctx.supported, device=str(dev), batch_size=p["batch_size"],
        protocol="fresh process; relevant model state + one input batch resident; training, other arm and data cache absent",
        resident_state_tensor_bytes=int(state_bytes),
        allocated_model_resident_bytes=resident, allocated_after_warmup_before_input_bytes=before_input,
        allocated_baseline_with_input_bytes=baseline, peak_allocated_bytes=peak,
        peak_delta_over_baseline_bytes=None if peak is None else peak - baseline,
        allocated_model_resident_mib=mib(resident), allocated_baseline_with_input_mib=mib(baseline),
        peak_allocated_mib=mib(peak), peak_delta_over_baseline_mib=None if peak is None else mib(peak - baseline),
        optional_max_reserved_bytes_not_a_primary_metric=reserved,
        note=None if cuda else "CPU test run: CUDA allocator counters are not available",
        precision=precision, environment=run_environment(ctx, dev), output_shape=list(out.shape))
    dump_json(ctx.out / ("memory_g.json" if arm == "G" else "memory_m.json"), result)
    log(f"memory {arm} done")
    return 0


# ----------------------------------------------------------------------------- orchestration
def build_parser():
    parser = argparse.ArgumentParser(description="CUB Round 3 seed-1996 inference-cost benchmark (GOD native vs M1 gate).")
    parser.add_argument("--base", required=True, help="prepared historical GOD tree (post CELL 3, exact source manifest)")
    parser.add_argument("--bundle", required=True, help="exported bundle (.pt, or the same native torch file named .zip)")
    parser.add_argument("--manifest", required=True, help="bundle manifest .json")
    parser.add_argument("--cub-root", required=True, help="original official CUB_200_2011 tree (images.txt, train_test_split.txt, images/)")
    parser.add_argument("--out", required=True, help="new output directory")
    parser.add_argument("--reference-log", help="pinned historical log (default: retrogod_cub_round3_s1996.txt next to this script)")
    parser.add_argument("--device", default="cuda", help="cuda (supported benchmark) or cpu (with --parity-only)")
    parser.add_argument("--parity-only", action="store_true", help="stop after the parity gate; nothing is measured")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (does not change results)")
    parser.add_argument("--worker", choices=WORKERS, help=argparse.SUPPRESS)
    parser.add_argument("--test-overrides", help=argparse.SUPPRESS)
    return parser


def spawn(ctx, name):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", name, "--base", str(ctx.base),
               "--bundle", str(ctx.bundle), "--manifest", str(ctx.manifest), "--cub-root", str(ctx.cub_root),
               "--out", str(ctx.out), "--reference-log", str(ctx.reference_log), "--device", ctx.args.device,
               "--num-workers", str(ctx.args.num_workers)]
    if ctx.overrides_file is not None:
        command += ["--test-overrides", str(ctx.overrides_file)]
    log(f"worker {name}")
    return subprocess.run(command, env=dict(os.environ, **{TOKEN_ENV: ctx.token})).returncode


def orchestrate(ctx):
    ctx.token = secrets.token_hex(32)               # fresh per run; only its hash is stored
    if ctx.out.exists() and any(ctx.out.iterdir()):
        raise FileExistsError(f"{ctx.out} already exists and is not empty; refusing to overwrite")
    ctx.out.mkdir(parents=True, exist_ok=True)
    bundle, manifest, sha = load_verified_bundle(ctx)
    prov_info, meta, expected, order = check_provenance(ctx, bundle)
    data_info = verify_cub(ctx, bundle)
    _, rels, labels, ids = ordered_test_samples(ctx, order)
    data_info.update(test_order_sha256=hashlib.sha256(json.dumps(rels).encode()).hexdigest(), n_test=len(rels),
                     test_image_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    dump_json(ctx.out / "manifest_env.json", dict(
        format=FORMAT, bundle=str(ctx.bundle), bundle_sha256=sha, bundle_bytes=manifest["bundle_bytes"],
        manifest=manifest, manifest_sha256=ctx.drv.sha256_file(ctx.manifest), pins={k: ctx.pins[k] for k in (
            "revision", "source_sha256", "checkpoint_sha256", "reference_log_sha256")},
        provenance=prov_info, data=data_info, bundle_environment=bundle["environment"],
        exporter_driver_sha256_in_manifest=manifest.get("driver_sha256"),
        exporter_driver_sha256_shipped=ctx.drv.sha256_file(DRIVER_FILE),
        script_sha256=ctx.drv.sha256_file(Path(__file__).resolve()), protocol=ctx.protocol,
        supported_measurement=ctx.supported, orchestrator_environment=ctx.drv.environment(),
        run=dict(token_sha256=hashlib.sha256(ctx.token.encode()).hexdigest(), parity_only=bool(ctx.args.parity_only),
                 signature=run_signature(ctx)),
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    del bundle
    gc.collect()
    log("inputs verified (manifest, bundle, source, reference log, class order, official CUB bytes/split)")
    code = spawn(ctx, "parity")
    if code != 0:
        log(f"STOP: parity worker exited {code}; nothing was measured")
        return code
    if ctx.args.parity_only:
        log("parity-only: done")
        return 0
    for name in ("latency", "memory-g", "memory-m"):
        code = spawn(ctx, name)
        if code != 0:
            log(f"STOP: worker {name} exited {code}")
            return code
    dump_json(ctx.out / "summary.json", dict(
        format=FORMAT, parity_passed=True, supported_measurement=ctx.supported,
        files=["manifest_env.json", "parity.json", "parity_predictions.npz", "latency_raw.json", "latency_summary.json",
               "memory_g.json", "memory_m.json"], finished=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    log(f"done: {ctx.out}")
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    ctx = Context(args)
    if args.worker is None:
        return orchestrate(ctx)
    ctx.drv._import_historical(ctx.base)            # chdir + sys.path of the historical tree (all paths already resolved)
    if args.worker == "parity":
        return run_parity(ctx)
    if args.worker == "latency":
        return run_latency(ctx)
    return run_memory(ctx, "G" if args.worker == "memory-g" else "M")


if __name__ == "__main__":
    sys.exit(main())
