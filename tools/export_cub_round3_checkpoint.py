#!/usr/bin/env python3
"""Rerun CUB Round 3 (seed 1996) with the exact historical GOD tree and export an inference bundle.

This driver lives OUTSIDE the historical GOD Python tree on purpose: the tree's source manifest is
pinned, so nothing may be added to it.  It

1. proves its inputs (post-CELL3 source manifest, backbone SHA-256, frozen config, reference log SHA-256),
2. imports ``main`` / ``trainer`` / ``utils.retro_learner`` from the historical base only,
3. wraps the original ``RetroMixin._rg_evaluate`` (original is called exactly once per stage) to capture,
   at the last stage, a CPU clone of the network, its dynamic LoRA / head topology, class metadata, the nine
   refitted M1 maps and the M1 calibration coefficients,
4. runs the original ``main.main()``,
5. only after main returned does it compare the final R0 / M1-gate counts and RTCM against the pinned
   reference log, write the bundle into a staging directory, reload it strictly in a fresh process and
   atomically rename the staging directory to the output directory.

Parity here is aggregate (per-task counts + RTCM), NOT a per-image claim.
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

PINS = dict(
    revision="4fd00af679240f781db3ad8b017dc891190cda39",
    source_sha256="a64b71a34064674383a2f50b475b5ab30d4e14af680a1fb4c4ab9bae0da8c01c",
    checkpoint_sha256="32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b",
    reference_log_sha256="d2559186bb24505e978e01f6931cc84022d7519f7141ac4f59be62ee34563ced",
    seed=1996,
    nb_tasks=10,
    n_test=5794,
    # arm -> (sum of correct (ALL), sum of routed (TP)) at the final stage
    totals={"r0": (4520, 4529), "m1gate": (4540, 4566)},
)
ALLOWED_OUT_ROOT = Path("/kaggle/working")
ARMS = ("r0", "m1gate")
BUNDLE_NAME = "cub_round3_s1996_bundle.pt"
MANIFEST_NAME = "cub_round3_s1996_bundle.manifest.json"
FORMAT = "retrogod-cub-round3-export/1"
PARITY_SCOPE = "aggregate per-task counts and RTCM versus the pinned historical log; not a per-image claim"


# ----------------------------------------------------------------------------- hashing / inputs
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest_sha256(base):
    """Same recipe as notebook prepare_round3: sha256 of json([(relpath, file sha256), ...]) over *.py."""
    base = Path(base)
    files = [(p.relative_to(base).as_posix(), sha256_file(p)) for p in sorted(base.rglob("*.py"))]
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def state_digest(state):
    import torch
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"non-tensor entry in state: {name}")
        digest.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prove_inputs(base, config_path, reference_log, pins):
    """Raise unless every pinned input matches.  Returns (config dict, provenance dict, reference text)."""
    base, config_path, reference_log = Path(base), Path(config_path), Path(reference_log)
    if not (base / "main.py").is_file() or not (base / "utils" / "retro_learner.py").is_file():
        raise RuntimeError(f"{base} is not a GOD tree")
    marker = base / "REVISION"
    if marker.is_file() and marker.read_text().strip() != pins["revision"]:
        raise RuntimeError("REVISION file differs from the pinned historical revision")
    actual = source_manifest_sha256(base)
    if actual != pins["source_sha256"]:
        raise RuntimeError(
            f"source manifest {actual} != pinned {pins['source_sha256']}: the tree must be revision "
            f"{pins['revision']} with LF line endings after the unchanged notebook CELL 3 patches, using the exact "
            "original backbone path")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    prov = cfg.get("rg_provenance")
    if not prov:
        raise RuntimeError("config has no rg_provenance (run the launcher preparation first)")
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
    }
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        raise RuntimeError(f"config/provenance differs from the frozen CUB Round 3 seed-1996 run: {bad}")
    checkpoint = Path(prov["checkpoint"])
    if sha256_file(checkpoint) != pins["checkpoint_sha256"]:
        raise RuntimeError("backbone checkpoint SHA-256 differs from the frozen in1k checkpoint")
    if sha256_file(reference_log) != pins["reference_log_sha256"]:
        raise RuntimeError("reference log SHA-256 differs from the pinned raw log")
    text = reference_log.read_text(encoding="utf-8", errors="replace")
    meta = parse_reference_meta(text)
    reference_prov = meta["provenance"]
    if {k: v for k, v in cfg.items() if k != "rg_provenance"} != reference_prov["full_config"]:
        raise RuntimeError("config differs from the pinned reference R1META provenance.full_config")
    differing = sorted(k for k in set(prov) | set(reference_prov)
                       if k != "code_input" and prov.get(k) != reference_prov.get(k))
    if differing:
        raise RuntimeError(f"rg_provenance differs from the pinned reference R1META provenance in: {differing}")
    import numpy as np
    order = np.random.RandomState(pins["seed"]).permutation(200).tolist()
    if (order != meta["class_order"]
            or hashlib.sha256(json.dumps(order).encode()).hexdigest() != prov.get("class_order_sha256")):
        raise RuntimeError("class order differs from the reference run")
    return cfg, prov, text, meta


# ----------------------------------------------------------------------------- parity
def parse_reference_meta(text):
    """The single [R1META] JSON line the original trainer logged (class order, counts, provenance)."""
    found = [line.split("[R1META] ", 1)[1] for line in text.splitlines()
             if "[retro_learner.py] => [R1META] " in line]
    if len(found) != 1:
        raise RuntimeError(f"expected exactly one logged [R1META] line, found {len(found)}")
    return json.loads(found[0])


_RTASK = re.compile(r"\[RTASK\] stage=(\d+) arm=(\w+) true=(\d+) correct=(\d+) routed=(\d+) n=(\d+)")
_RTCM = re.compile(r"\[RTCM\] task=(\d+) variant=(\w+) true=(\d+): ((?:\d+ ?)+)\s*$")


def parse_counts(lines, stage, nb_tasks):
    """lines: raw log lines or log messages.  Returns {arm: {"tasks": [(correct, routed, n)], "rtcm": [[...]]}}."""
    out = {arm: {"tasks": {}, "rtcm": {}} for arm in ARMS}
    for line in lines:
        m = _RTASK.search(line)
        if m and int(m[1]) == stage and m[2] in ARMS:
            true = int(m[3])
            if true in out[m[2]]["tasks"]:
                raise ValueError(f"duplicate [RTASK] {m[2]} true={true}")
            out[m[2]]["tasks"][true] = (int(m[4]), int(m[5]), int(m[6]))
            continue
        m = _RTCM.search(line.rstrip("\n"))
        if m and int(m[1]) == stage and m[2] in ARMS:
            true = int(m[3])
            if true in out[m[2]]["rtcm"]:
                raise ValueError(f"duplicate [RTCM] {m[2]} true={true}")
            out[m[2]]["rtcm"][true] = [int(v) for v in m[4].split()]
    result = {}
    for arm, parts in out.items():
        if sorted(parts["tasks"]) != list(range(nb_tasks)) or sorted(parts["rtcm"]) != list(range(nb_tasks)):
            raise ValueError(f"incomplete final-stage counts for arm {arm}")
        result[arm] = {"tasks": [parts["tasks"][i] for i in range(nb_tasks)],
                       "rtcm": [parts["rtcm"][i] for i in range(nb_tasks)]}
    return result


def check_totals(counts, pins, label):
    for arm, (all_total, tp_total) in pins["totals"].items():
        tasks = counts[arm]["tasks"]
        got = (sum(c for c, _, _ in tasks), sum(r for _, r, _ in tasks))
        n = sum(n for _, _, n in tasks)
        if got != (all_total, tp_total) or n != pins["n_test"]:
            raise RuntimeError(f"{label}: {arm} counts {got} on n={n} differ from pinned {(all_total, tp_total)}")
        for true, (_, routed, n_true) in enumerate(tasks):
            row = counts[arm]["rtcm"][true]
            if sum(row) != n_true or row[true] != routed:
                raise RuntimeError(f"{label}: {arm} RTCM row {true} is inconsistent with its counts")


def compare_counts(expected, observed):
    """Exact comparison; returns the list of differences (empty means parity)."""
    diffs = []
    for arm in ARMS:
        for key in ("tasks", "rtcm"):
            for i, (e, o) in enumerate(zip(expected[arm][key], observed[arm][key])):
                if list(e) != list(o):
                    diffs.append(f"{arm} {key}[{i}]: expected {list(e)} observed {list(o)}")
    return diffs


# ----------------------------------------------------------------------------- capture
class _LineCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        message = record.getMessage()
        if "[RTASK]" in message or "[RTCM]" in message:
            self.lines.append(message)


def capture_topology(net):
    """Dynamic structure that a state_dict alone does not carry."""
    bb, fc = net.backbone, net.fc
    blocks = []
    for blk in bb.blocks:
        entry = {}
        for name in ("q_proj", "k_proj", "v_proj"):
            layer = getattr(blk.attn, name)
            entry[name] = dict(
                n_lora=len(layer.lora_As), n_lora_B=len(layer.lora_Bs), r=int(layer.r),
                lora_alpha=float(layer.lora_alpha), task_scalings=[float(s) for s in layer.task_scalings],
                task_scaling_EMA=float(layer.task_scaling_EMA), ns_A_none=layer.ns_A is None,
                ns_B_none=layer.ns_B is None, ns_scale=float(layer.ns_scale))
        blocks.append(entry)
    n_lora = {e[n]["n_lora"] for e in blocks for n in e}
    if len(n_lora) != 1:
        raise RuntimeError(f"inconsistent LoRA counts across blocks: {sorted(n_lora)}")
    return dict(
        blocks=blocks, n_lora=n_lora.pop(), select=int(bb.select), cur_task=int(net._cur_task),
        fc=dict(num_classes=int(fc.num_classes), in_channels=int(fc.in_channels), hidden=int(fc.hidden),
                classes_per_task=int(fc.classes_per_task), n_mapping_layers=len(fc.mapping_layer)),
        simple_fc=dict(in_features=int(net.simple_fc.in_features), out_features=int(net.simple_fc.out_features),
                       s=float(net.simple_fc.s), m=float(net.simple_fc.m)),
    )


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def environment():
    import numpy
    import torch
    env = dict(python=str(sys.version), platform=str(platform.platform()), torch=str(torch.__version__),
               numpy=str(numpy.__version__),
               cuda=None if torch.version.cuda is None else str(torch.version.cuda),
               cudnn=None if torch.backends.cudnn.version() is None else int(torch.backends.cudnn.version()),
               cuda_available=torch.cuda.is_available(),
               tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
               tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
               float32_matmul_precision=str(torch.get_float32_matmul_precision()),
               cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
               cudnn_benchmark=bool(torch.backends.cudnn.benchmark))
    try:
        import timm
        env["timm"] = str(timm.__version__)
    except ImportError:
        env["timm"] = None
    if torch.cuda.is_available():
        env["gpu"] = str(torch.cuda.get_device_name(0))
    try:
        env["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        env["nvidia_smi"] = None
    return json.loads(json.dumps(env))   # plain str/int/bool/None only: loadable with weights_only=True


class Capture:
    """Hooks the original `_rg_evaluate`; holds everything needed to build the bundle."""

    def __init__(self, nb_tasks, meta=None):
        self.nb_tasks = nb_tasks
        self.meta = meta
        self.calls = {}
        self.handler = _LineCapture()
        self.snapshot = None

    def install(self, retro_learner_module):
        import inspect
        mixin = retro_learner_module.RetroMixin
        original = mixin._rg_evaluate
        if list(inspect.signature(original).parameters) != ["self", "t", "variants", "maps", "calib"]:
            raise RuntimeError("unexpected _rg_evaluate signature: wrong historical base")
        capture = self

        def _rg_evaluate(self, t, variants, maps, calib):
            capture._before(t)
            result = original(self, t, variants, maps, calib)   # the original evaluation, exactly once per stage
            capture._after(self, t, maps, calib)
            return result

        mixin._rg_evaluate = _rg_evaluate

    def _before(self, t):
        if t in self.calls or t != len(self.calls):
            raise RuntimeError(f"_rg_evaluate stage {t} out of order or repeated")
        self.calls[t] = 1
        if t == 0:
            logging.getLogger().addHandler(self.handler)   # after trainer.basicConfig installed its handlers

    def _after(self, learner, t, maps, calib):
        if t != self.nb_tasks - 1:
            return
        net = learner._network
        fc = net.fc
        if "m1" not in maps or "m1" not in calib or sorted(maps["m1"]) != list(range(t + 1)):
            raise RuntimeError("M1 maps/coefficients are not available at the final stage")
        for j in range(t):
            if maps["m1"][j] is fc.mapping_layer[j]:
                raise RuntimeError(f"M1 head {j} was not refitted")
        if maps["m1"][t] is not fc.mapping_layer[t]:
            raise RuntimeError("M1 newest head must be the original mapping")
        dm = learner.data_manager
        import numpy as np
        sizes = [int(dm.get_task_size(u)) for u in range(dm.nb_tasks)]
        if self.meta is not None and (
                [int(c) for c in dm._class_order] != self.meta["class_order"]
                or np.bincount(dm._train_targets).tolist() != self.meta["train_counts"]
                or np.bincount(dm._test_targets).tolist() != self.meta["test_counts"]):
            raise RuntimeError("live class order or class counts differ from the reference run")
        self.snapshot = dict(
            network_state=cpu_state(net),
            topology=capture_topology(net),
            m1_maps={str(j): cpu_state(maps["m1"][j]) for j in range(t)},
            m1_coefficients={str(j): [float(calib["m1"][j][0]), float(calib["m1"][j][1])] for j in range(t + 1)},
            class_metadata=dict(
                class_order=[int(c) for c in dm._class_order], task_sizes=sizes, nb_tasks=int(dm.nb_tasks),
                nb_classes=int(dm.nb_classes),
                train_counts=np.bincount(dm._train_targets).tolist(), test_counts=np.bincount(dm._test_targets).tolist()),
            environment=environment(),
        )

    def finish(self):
        logging.getLogger().removeHandler(self.handler)


# ----------------------------------------------------------------------------- bundle
def build_bundle(snapshot, cfg, prov, pins, parity, started, finished):
    topo, state = snapshot["topology"], snapshot["network_state"]
    return {
        "format": FORMAT,
        "network_state": state,
        "topology": topo,
        "class_metadata": snapshot["class_metadata"],
        "m1": dict(route_arm="m1gate", source="m1", maps=snapshot["m1_maps"],
                   coefficients=snapshot["m1_coefficients"]),
        "config": cfg,
        "provenance": prov,
        "environment": snapshot["environment"],
        "parity": dict(scope=PARITY_SCOPE, **parity),
        "digests": dict(network_state=state_digest(state),
                        m1_maps=state_digest({f"{j}.{k}": v for j, s in snapshot["m1_maps"].items()
                                              for k, v in s.items()})),
        "pins": {k: pins[k] for k in ("revision", "source_sha256", "checkpoint_sha256", "reference_log_sha256")},
        "driver_sha256": sha256_file(__file__),
        "timing": dict(started=started, finished=finished),
    }


def write_staged(bundle, staging):
    import torch
    staging.mkdir(exist_ok=True)
    path = staging / BUNDLE_NAME
    torch.save(bundle, path)
    manifest = dict(
        format=FORMAT, bundle=BUNDLE_NAME, bundle_sha256=sha256_file(path), bundle_bytes=path.stat().st_size,
        digests=bundle["digests"], pins=bundle["pins"], parity_scope=PARITY_SCOPE,
        parity=bundle["parity"], driver_sha256=bundle["driver_sha256"], environment=bundle["environment"],
        topology_summary=dict(n_lora=bundle["topology"]["n_lora"], cur_task=bundle["topology"]["cur_task"],
                              select=bundle["topology"]["select"], m1_refit_heads=sorted(bundle["m1"]["maps"], key=int)),
    )
    (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def verify_bundle(directory, base):
    """Strict reload in this (fresh) process using the historical classes from `base`.  Raises on any mismatch."""
    import torch
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    path = directory / manifest["bundle"]
    if sha256_file(path) != manifest["bundle_sha256"]:
        raise RuntimeError("bundle SHA-256 differs from its manifest")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["format"] != FORMAT:
        raise RuntimeError("unknown bundle format")
    if (state_digest(bundle["network_state"]) != bundle["digests"]["network_state"]
            or bundle["digests"] != manifest["digests"]):
        raise RuntimeError("network state digest mismatch")
    net = rebuild_network(bundle, base)
    reloaded = {k: v for k, v in net.state_dict().items()}
    if state_digest(reloaded) != bundle["digests"]["network_state"]:
        raise RuntimeError("reloaded network differs from the saved state")
    if capture_topology(net) != bundle["topology"]:
        raise RuntimeError("reloaded topology differs from the saved topology")
    maps = rebuild_m1_maps(bundle, net)
    flat = {f"{j}.{k}": v for j, m in maps.items() for k, v in m.state_dict().items()}
    if state_digest(flat) != bundle["digests"]["m1_maps"]:
        raise RuntimeError("reloaded M1 maps differ")
    coefficients = bundle["m1"]["coefficients"]
    n = bundle["topology"]["n_lora"]
    if sorted(coefficients, key=int) != [str(j) for j in range(n)] or len(maps) != n - 1:
        raise RuntimeError("M1 maps/coefficients have the wrong head count")
    if not all(len(c) == 2 and all(v == v and abs(v) != float("inf") for v in c) for c in coefficients.values()):
        raise RuntimeError("non-finite M1 coefficient")
    return dict(bundle_sha256=manifest["bundle_sha256"], heads=n, m1_refit_heads=len(maps))


def _import_historical(base):
    base = Path(base).resolve()
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]
    for name in ("main", "trainer", "utils", "models", "backbone"):
        mod = sys.modules.get(name)
        if mod is not None and not _under(getattr(mod, "__file__", None) or "", base):
            raise RuntimeError(f"module {name} already imported from outside {base}")
    sys.path.insert(0, str(base))
    os.chdir(base)


def _under(path, base):
    try:
        Path(path).resolve().relative_to(Path(base).resolve())
        return True
    except (ValueError, OSError):
        return False


def rebuild_network(bundle, base):
    import torch
    _import_historical(base)
    from utils.inc_net import IncrementalNet_ETF_mutli_lora
    topo, cm = bundle["topology"], bundle["class_metadata"]
    args = dict(bundle["config"])
    args["device"] = [torch.device("cpu")]
    net = IncrementalNet_ETF_mutli_lora(args, True)
    for _ in range(topo["n_lora"]):
        net.backbone.add_task()
    net.update_simplefc(cm["nb_classes"])
    net.update_fc(args["increment"], args["hidden"], args["increment"])
    for _ in range(topo["fc"]["n_mapping_layers"]):
        net.fc.add_task_layer()
    net._cur_task = topo["cur_task"]
    net.backbone.select = topo["select"]
    for blk, saved in zip(net.backbone.blocks, topo["blocks"]):
        for name, spec in saved.items():
            layer = getattr(blk.attn, name)
            layer.task_scalings = list(spec["task_scalings"])
            layer.task_scaling_EMA = spec["task_scaling_EMA"]
            layer.ns_scale = spec["ns_scale"]
    net.load_state_dict(bundle["network_state"], strict=True)
    return net.eval()


def rebuild_m1_maps(bundle, net):
    import torch
    maps = {}
    for j, state in bundle["m1"]["maps"].items():
        module = copy_module(net.fc.mapping_layer[int(j)])
        module.load_state_dict(state, strict=True)
        maps[int(j)] = module.eval()
    return maps


def copy_module(module):
    import copy
    return copy.deepcopy(module)


# ----------------------------------------------------------------------------- run
def run_export(base, config_path, reference_log, out, pins=PINS, allowed_root=None):
    # resolve every path BEFORE the historical import chdirs into the GOD tree
    base, out = Path(base).resolve(), Path(out).resolve()
    config_path, reference_log = Path(config_path).resolve(), Path(reference_log).resolve()
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if out == root or root not in out.parents:
            raise ValueError(f"--out must be a directory under {root}")
    if out.exists():
        raise FileExistsError(f"{out} already exists; refusing to overwrite")
    cfg, prov, reference_text, meta = prove_inputs(base, config_path, reference_log, pins)
    expected = parse_counts(reference_text.splitlines(), pins["nb_tasks"] - 1, pins["nb_tasks"])
    check_totals(expected, pins, "reference log")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _import_historical(base)
    import main as main_module
    import trainer
    import utils.retro_learner as retro_learner
    for module in (main_module, trainer, retro_learner):
        if not _under(module.__file__, base):
            raise RuntimeError(f"{module.__name__} was not imported from {base}")
    capture = Capture(pins["nb_tasks"], meta)
    capture.install(retro_learner)
    argv = sys.argv
    sys.argv = ["main.py", "--config", str(config_path)]
    try:
        main_module.main()                      # original entry point; any failure propagates -> nothing published
    finally:
        sys.argv = argv
        capture.finish()
    if sorted(capture.calls) != list(range(pins["nb_tasks"])) or capture.snapshot is None:
        raise RuntimeError("the original evaluation did not run once for every stage")
    observed = parse_counts(capture.handler.lines, pins["nb_tasks"] - 1, pins["nb_tasks"])
    check_totals(observed, pins, "live run")
    diffs = compare_counts(expected, observed)
    if diffs:
        raise RuntimeError("final R0/M1 counts or RTCM differ from the historical log: " + "; ".join(diffs[:5]))
    finished = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    parity = dict(arms=list(ARMS), totals={a: list(t) for a, t in pins["totals"].items()},
                  per_task={a: [list(x) for x in observed[a]["tasks"]] for a in ARMS},
                  rtcm={a: observed[a]["rtcm"] for a in ARMS}, matches_reference=True)
    bundle = build_bundle(capture.snapshot, cfg, prov, pins, parity, started, finished)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{out.name}.staging-", dir=out.parent))   # uniquely ours
    try:
        write_staged(bundle, staging)
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--verify", str(staging),
                                 "--base", str(base)], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError("fresh-process reload failed:\n" + result.stdout + result.stderr)
        if out.exists():
            raise FileExistsError(f"{out} appeared during the run; refusing to overwrite")
        os.chmod(staging, 0o755)
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="historical GOD tree (BASE_EXEC_DIR)")
    parser.add_argument("--config")
    parser.add_argument("--reference-log")
    parser.add_argument("--out")
    parser.add_argument("--verify", help="reload an exported directory strictly and exit")
    args = parser.parse_args(argv)
    if args.verify:
        print(json.dumps(verify_bundle(args.verify, args.base)))
        return 0
    if not (args.config and args.reference_log and args.out):
        parser.error("--config, --reference-log and --out are required")
    out = run_export(args.base, args.config, args.reference_log, args.out, allowed_root=ALLOWED_OUT_ROOT)
    print(f"[EXPORT] published {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
