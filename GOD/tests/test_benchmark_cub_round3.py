"""Tests for tools/benchmark_cub_round3.py (CUB Round 3 seed-1996 inference-cost benchmark).

CPU-only and synthetic: the REAL 4fd00af architecture and the REAL untouched historical `_rg_evaluate` come from
`git archive` (offline constructor patched, legacy timm import compat scoped to the fixture), the data is a tiny fake
official-CUB tree, and the pinned log is produced by running the real historical evaluator on the fixture bundle.
Heavy end-to-end cases run through the CLI in fresh subprocesses.  Nothing here claims a GPU result.
Run: python -m unittest GOD/tests/test_benchmark_cub_round3.py
"""
import copy
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"
BENCH = TOOLS / "benchmark_cub_round3.py"
REVISION = "4fd00af679240f781db3ad8b017dc891190cda39"
RAW_LOG = REPO / "hinam_log" / "New" / "18_12_26" / "retrogod_cub_round3_s1996.txt"

sys.path.insert(0, str(TOOLS))
import export_cub_round3_checkpoint as driver  # noqa: E402

_spec = importlib.util.spec_from_file_location("benchmark_cub_round3", BENCH)
bench = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bench
_spec.loader.exec_module(bench)

N_CLASSES = 60
SPEC = dict(n_classes=N_CLASSES, n_images=2 * N_CLASSES, n_train=N_CLASSES, n_test=N_CLASSES)
PROTOCOL = dict(batch_size=8, warmup=2, blocks=3, block_batches=1)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def make_fake_cub(root):
    """Official-CUB layout: classes NNN.Name, one train (a_) and one test (b_) JPEG per class."""
    from PIL import Image
    rng = np.random.RandomState(7)
    lines, split, key = [], [], 1
    for c in range(N_CLASSES):
        directory = f"{c + 1:03d}.Class_{c}"
        (root / "images" / directory).mkdir(parents=True)
        for prefix, flag in (("a", 1), ("b", 0)):
            rel = f"{directory}/{prefix}_{key:04d}.jpg"
            Image.fromarray(rng.randint(0, 255, (40, 48, 3), dtype=np.uint8)).save(root / "images" / rel, quality=95)
            lines.append(f"{key} {rel}")
            split.append(f"{key} {flag}")
            key += 1
    (root / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "train_test_split.txt").write_text("\n".join(split) + "\n", encoding="utf-8")


def independent_data_inputs(root):
    """Notebook recipe re-implemented independently of the benchmark module."""
    images = dict(line.split() for line in (root / "images.txt").read_text().splitlines())
    split = dict(line.split() for line in (root / "train_test_split.txt").read_text().splitlines())
    sets = {"train": [], "test": []}
    for key, rel in images.items():
        sets["train" if split[key] == "1" else "test"].append(rel)
    manifest = [(name, rel, sha256_bytes((root / "images" / rel).read_bytes()))
                for name in ("train", "test") for rel in sorted(sets[name])]
    classes = sorted({rel.split("/")[0] for rel in images.values()})
    counts = {n: [sum(r.startswith(c + "/") for r in sets[n]) for c in classes] for n in sets}
    return dict(split="official", images_sha256=sha256_bytes((root / "images.txt").read_bytes()),
                split_sha256=sha256_bytes((root / "train_test_split.txt").read_bytes()),
                file_manifest_sha256=hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
                train_class_counts=counts["train"], test_class_counts=counts["test"],
                train="/fake/train", test="/fake/test")


def git_archive(dest):
    try:
        archive = subprocess.run(["git", "archive", REVISION, "GOD"], cwd=REPO, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest)
    return True


BUILDER = r'''
import copy, json, logging, sys
from pathlib import Path
from types import SimpleNamespace
tools, base, work, cub, plan_file = sys.argv[1:6]
sys.path.insert(0, tools)
import export_cub_round3_checkpoint as d
d._import_historical(base)
import numpy as np, torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils.inc_net import IncrementalNet_ETF_mutli_lora
from utils.data import CUB
from utils.data_manager import DummyDataset
import utils.retro_learner as RL

plan = json.load(open(plan_file))
cfg, meta, pins = plan["cfg"], plan["meta"], plan["pins"]
work, cub = Path(work), Path(cub)
args = dict(cfg); args["device"] = [torch.device("cpu")]
torch.manual_seed(0)
net = IncrementalNet_ETF_mutli_lora(args, True)
n_heads, size, n_cls = 3, 20, 60
m1, calib_m1 = {}, {}
for t in range(n_heads):
    net.backbone.add_task(); net._cur_task += 1
    if t == 0:
        net.update_simplefc(n_cls); net.update_fc(size, args["hidden"], size)
    else:
        net.backbone.unfreeze_lora([t], args["free"])
    net.fc.add_task_layer()
    with torch.no_grad():
        for blk in net.backbone.blocks:
            blk.attn.q_proj.lora_Bs[-1].normal_()
        net.fc.mapping_layer[-1][1].weight.add_(0.02 * torch.randn_like(net.fc.mapping_layer[-1][1].weight))
net.eval()
for j in range(n_heads - 1):
    m1[j] = copy.deepcopy(net.fc.mapping_layer[j])
    with torch.no_grad():
        m1[j][1].weight.add_(0.05 * torch.randn_like(m1[j][1].weight))
coeffs = {j: (1.0 + 0.1 * j, -0.05 * j) for j in range(n_heads)}

# data in the historical order (ImageFolder + DataManager class-by-class selection), built independently
order = meta["class_order"]
images = dict(line.split() for line in (cub / "images.txt").read_text().splitlines())
split = dict(line.split() for line in (cub / "train_test_split.txt").read_text().splitlines())
test_paths = {str(cub / "images" / rel) for key, rel in images.items() if split[key] == "0"}
imgs = [(p, l) for p, l in datasets.ImageFolder(str(cub / "images")).imgs if p in test_paths]
x_all = np.array([p for p, _ in imgs]); y_all = np.array([order.index(l) for _, l in imgs])
data = np.concatenate([x_all[y_all == c] for c in range(n_cls)]); targets = np.concatenate([y_all[y_all == c] for c in range(n_cls)])
dataset = DummyDataset(data, targets, transforms.Compose([*CUB.test_trsf, *CUB.common_trsf]), True)
loader = DataLoader(dataset, batch_size=7, shuffle=False, num_workers=0)   # unlike the benchmark batch size on purpose

t = n_heads - 1
by_stage = {v: [[np.zeros(2)] * (s + 1) for s in range(t)] for v in ("r0", "m1gate")}
class Oracle(RL.RetroMixin):
    pass
dummy = Oracle.__new__(Oracle)          # real mixin methods (incl. the Round 3 task logger) on a bare object
dummy.__dict__.update(_network=net, _device=torch.device("cpu"), test_loader=loader, _rg_round1=True, _rg_round3=True,
                      _rg_task_accuracy=by_stage, args={},
                      data_manager=SimpleNamespace(get_task_size=lambda u: size, nb_tasks=n_heads))
maps = {"r0": {j: net.fc.mapping_layer[j] for j in range(n_heads)}, "m1": {**m1, t: net.fc.mapping_layer[t]}}
calib = {"r0": None, "m1": coeffs}
lines = []
class H(logging.Handler):
    def emit(self, r):
        m = r.getMessage()
        if "[RTASK]" in m or "[RTCM]" in m: lines.append("[retro_learner.py] => " + m)
logging.getLogger().addHandler(H()); logging.getLogger().setLevel(logging.INFO)
with torch.no_grad():
    RL.RetroMixin._rg_evaluate(dummy, t, ["r0", "m1gate"], maps, calib)
counts = d.parse_counts(lines, t, n_heads)
pins["totals"] = {a: [sum(c for c, _, _ in v["tasks"]), sum(r for _, r, _ in v["tasks"])] for a, v in counts.items()}
text = "2026-12-19 00:00:00,000 [retro_learner.py] => [R1META] " + json.dumps(meta) + "\n" + "\n".join(lines) + "\n"
(work / "reference.txt").write_text(text, encoding="utf-8")
pins["reference_log_sha256"] = d.sha256_file(work / "reference.txt")
snapshot = dict(network_state=d.cpu_state(net), topology=d.capture_topology(net),
                m1_maps={str(j): d.cpu_state(m1[j]) for j in m1},
                m1_coefficients={str(j): list(c) for j, c in coeffs.items()},
                class_metadata=dict(class_order=order, task_sizes=[size] * n_heads, nb_tasks=n_heads, nb_classes=n_cls,
                                    train_counts=meta["train_counts"], test_counts=meta["test_counts"]),
                environment=d.environment())
parity = dict(arms=["r0", "m1gate"], totals=pins["totals"], matches_reference=True)
bundle = d.build_bundle(snapshot, cfg, cfg["rg_provenance"], pins, parity, "t0", "t1")
(work / "export").mkdir()
d.write_staged(bundle, work / "export")
json.dump(pins, open(work / "pins.json", "w"))
print("BUILT", pins["totals"])
'''


@unittest.skipUnless(RAW_LOG.is_file(), "the raw reference log is not present")
class EndToEnd(unittest.TestCase):
    """Real architecture + real historical evaluator, CPU, tiny data.  Heavy fixtures are built once."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        if not git_archive(cls.root / "hist"):
            cls.tmp.cleanup()
            raise unittest.SkipTest(f"git revision {REVISION} is not available")
        cls.base = cls.root / "hist" / "GOD"
        cls.checkpoint = cls.root / "weights.safetensors"
        cls.checkpoint.write_bytes(b"fake backbone")
        lora = cls.base / "backbone" / "Lora_vit.py"
        text = lora.read_text(encoding="utf-8").replace("pretrained=True", "pretrained=False")
        anchor = 'checkpoint_model=timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)'
        assert anchor in text
        # stand-in for the notebook CELL 3 patch: the real one calls timm load_checkpoint(model, "<pinned path>", strict=False)
        text = text.replace(anchor, anchor + "\n    load_checkpoint = lambda model, path, strict=False: None"
                            "\n    load_checkpoint(checkpoint_model, " + repr(str(cls.checkpoint)) + ", strict=False)", 1)
        lora.write_text(text, encoding="utf-8")
        linears = cls.base / "backbone" / "linears.py"            # legacy timm import compat, fixture only
        linears.write_text(linears.read_text(encoding="utf-8").replace(
            "from timm.models.layers.weight_init import trunc_normal_", "from timm.layers import trunc_normal_"), encoding="utf-8")
        cls.cub = cls.root / "CUB_200_2011"
        make_fake_cub(cls.cub)
        real = driver.parse_reference_meta(RAW_LOG.read_text(encoding="utf-8", errors="replace"))
        order = np.random.RandomState(1996).permutation(N_CLASSES).tolist()
        prov = dict(real["provenance"], checkpoint=str(cls.checkpoint), tasks=3,
                    checkpoint_sha256=driver.sha256_file(cls.checkpoint),
                    source_sha256=driver.source_manifest_sha256(cls.base),
                    class_order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
                    data_inputs=independent_data_inputs(cls.cub), full_config=real["provenance"]["full_config"])
        cfg = dict(real["provenance"]["full_config"], rg_provenance=prov)
        meta = dict(class_order=order, train_counts=[1] * N_CLASSES, test_counts=[1] * N_CLASSES, provenance=prov)
        pins = dict(revision=REVISION, source_sha256=prov["source_sha256"], checkpoint_sha256=prov["checkpoint_sha256"],
                    reference_log_sha256="", seed=1996, nb_tasks=3, n_test=N_CLASSES, totals={})
        plan = cls.root / "plan.json"
        plan.write_text(json.dumps(dict(cfg=cfg, meta=meta, pins=pins)), encoding="utf-8")
        built = subprocess.run([sys.executable, "-c", BUILDER, str(TOOLS), str(cls.base), str(cls.root), str(cls.cub),
                                str(plan)], capture_output=True, text=True)
        if built.returncode != 0:
            cls.tmp.cleanup()
            raise RuntimeError("fixture build failed:\n" + built.stdout[-2000:] + built.stderr[-4000:])
        cls.export = cls.root / "export"
        cls.bundle = cls.export / driver.BUNDLE_NAME
        cls.manifest = cls.export / driver.MANIFEST_NAME
        cls.pins = json.loads((cls.root / "pins.json").read_text())
        cls.reference = cls.root / "reference.txt"
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def overrides(self, pins=None):
        type(self).n += 1
        path = self.root / f"overrides{self.n}.json"
        path.write_text(json.dumps(dict(pins=pins or self.pins, spec=SPEC, protocol=PROTOCOL)), encoding="utf-8")
        return path

    def common(self, out, *, reference=None, overrides=None, base=None, manifest=None, bundle=None):
        return ["--base", str(base or self.base), "--bundle", str(bundle or self.bundle),
                "--manifest", str(manifest or self.manifest), "--cub-root", str(self.cub), "--out", str(out),
                "--reference-log", str(reference or self.reference), "--device", "cpu", "--num-workers", "0",
                "--test-overrides", str(overrides or self.overrides())]

    def cli(self, out, extra=(), **kw):
        return subprocess.run([sys.executable, str(BENCH), *self.common(out, **kw), *extra], capture_output=True, text=True)

    def load(self, out, name):
        return json.loads((Path(out) / name).read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- success path
    def test_parity_only_stops_before_any_measurement(self):
        out = self.parity_dir()
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["manifest_env.json", "parity.json", "parity_predictions.npz"])
        parity = self.load(out, "parity.json")
        self.assertEqual(parity["run_token_sha256"], self.load(out, "manifest_env.json")["run"]["token_sha256"])
        self.assertTrue(parity["provenance"]["pretrained_loader"]["sha256"])
        self.assertTrue(parity["passed"])
        self.assertEqual((parity["n_images"], parity["n_batches"], parity["last_batch_size"], parity["full_batches"]),
                         (60, 8, 4, 7))                                                   # B8 incl. the 4-image tail
        for pair in parity["per_image"].values():
            self.assertEqual((pair["head_mismatches"], pair["class_mismatches"]), (0, 0))
        self.assertEqual(parity["aggregate"]["deployed_vs_pinned_log_differences"], [])
        self.assertEqual(parity["aggregate"]["reference_vs_pinned_log_differences"], [])
        self.assertEqual(parity["aggregate"]["evaluator_logged_rtcm_equals_traced"], {"r0": True, "m1gate": True})
        self.assertIn("No per-image equality with the original run is claimed", parity["scope"])
        self.assertIn("unavailable", parity["reference"]["original_run_per_image_vectors"])
        self.assertGreater(parity["reference"]["trace_line_events"], 0)
        npz = np.load(out / "parity_predictions.npz")
        self.assertEqual(len(npz["image_ids"]), 60)
        self.assertTrue(np.array_equal(npz["m_cls"], npz["ref_m1gate_cls"]))
        env = self.load(out, "manifest_env.json")
        self.assertEqual(env["bundle_sha256"], driver.sha256_file(self.bundle))
        self.assertEqual(env["data"]["n_test"], 60)
        self.assertFalse(env["supported_measurement"])                  # test overrides => never a supported measurement

    def test_full_cpu_pipeline_saves_raw_paired_latency_and_per_arm_memory(self):
        out = self.root / "o_full"
        result = self.cli(out)
        self.assertEqual(result.returncode, 0, result.stdout[-2500:] + result.stderr[-4000:])
        raw, summary = self.load(out, "latency_raw.json"), self.load(out, "latency_summary.json")
        self.assertEqual([b["order"] for b in raw["blocks"]], [["G", "M"], ["M", "G"], ["G", "M"]])
        self.assertEqual([b["batch_indices"] for b in raw["blocks"]], [[2], [3], [4]])
        self.assertEqual({a: len(s) for a, s in raw["warmup_seconds"].items()}, {"G": 2, "M": 2})
        self.assertTrue(all(len(b["G_seconds"]) == len(b["M_seconds"]) == 1 for b in raw["blocks"]))
        self.assertIn("not end-to-end latency from raw images", raw["scope"])
        self.assertEqual(summary["arms"]["G"]["ms_per_batch"]["n"], 3)
        self.assertIsNotNone(summary["arms"]["M"]["images_per_s"]["sd"])
        self.assertEqual(len(summary["paired_blocks"]), 3)
        for name in ("memory_g.json", "memory_m.json"):
            memory = self.load(out, name)
            self.assertIsNone(memory["peak_allocated_bytes"])            # CPU run: no CUDA counters, never a GPU claim
            self.assertEqual(memory["output_shape"], [8])
        g, m = self.load(out, "memory_g.json"), self.load(out, "memory_m.json")
        self.assertGreater(m["resident_state_tensor_bytes"], g["resident_state_tensor_bytes"])   # M1 maps only in the M arm
        self.assertTrue((out / "summary.json").is_file())

    # ---------------------------------------------------------------- never measure on any mismatch
    def test_tampered_reference_log_is_refused_before_any_worker(self):
        lines = self.reference.read_text(encoding="utf-8").splitlines()
        i = next(k for k, l in enumerate(lines) if "[RTASK]" in l and "arm=r0" in l)
        m = driver._RTASK.search(lines[i])
        lines[i] = lines[i].replace(f"correct={m[4]}", f"correct={int(m[4]) + 1}")
        tampered = self.root / "tampered_reference.txt"
        tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pins = dict(self.pins, reference_log_sha256=driver.sha256_file(tampered))
        # the bundle pins the original reference-log hash, so even a re-pinned tampered log is refused at verification
        refused = self.cli(self.root / "o_tamper_a", reference=tampered, overrides=self.overrides(pins))
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("pins differ", refused.stderr)
        self.assertFalse((self.root / "o_tamper_a" / "parity.json").exists())

    def test_deployed_path_mismatch_is_reported_and_nothing_is_measured(self):
        out = self.root / "o_perturbed"
        harness = f'''
import sys
sys.path.insert(0, {str(TOOLS)!r})
import benchmark_cub_round3 as B
orig_m, orig_top1 = B.Runtime.m, B.Runtime.top1
def bad_m(self, x):
    head, cls = orig_m(self, x)
    head = head.clone(); head[0] = (head[0] + 1) % self.n
    return head, cls
def bad_top1(logits):
    return torch.topk(logits, k=5, dim=1)[1][:, 1]          # a deliberately different winner
import torch
B.Runtime.m = bad_m
B.Runtime.top1 = staticmethod(bad_top1)
common = {self.common(out)!r}
import os
def spawn(ctx, name):
    os.environ[B.TOKEN_ENV] = ctx.token                  # same as the real spawn, but in-process so the patches apply
    return B.main(["--worker", name, *common])
B.spawn = spawn
sys.exit(B.main(common))
'''
        result = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stdout[-2500:] + result.stderr[-4000:])
        parity = self.load(out, "parity.json")
        self.assertFalse(parity["passed"])
        self.assertGreater(parity["per_image"]["M_vs_m1gate"]["head_mismatches"], 0)
        self.assertGreater(parity["per_image"]["G_vs_r0"]["class_mismatches"], 0)
        self.assertTrue(parity["aggregate"]["deployed_vs_pinned_log_differences"])      # aggregates also disagree
        self.assertTrue(parity["failures"])
        self.assertFalse((out / "latency_raw.json").exists())
        self.assertFalse((out / "memory_g.json").exists())

    @classmethod
    def parity_dir(cls):
        """One real CPU parity-only run, shared by the stale / direct worker tests."""
        if getattr(cls, "_parity_out", None) is None:
            out = cls.root / "o_shared_parity"
            result = subprocess.run([sys.executable, str(BENCH), *cls.common_for(out), "--parity-only"], capture_output=True, text=True)
            assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
            cls._parity_out = out
        return cls._parity_out

    @classmethod
    def common_for(cls, out, **kw):
        probe = cls("test_cpu_without_overrides_is_not_a_supported_measurement")
        return probe.common(out, **kw)

    def forged_dir(self, name, *, token="forged-token", parity_only=False, edit=None):
        """Copy of a finished parity-only run whose manifest claims a (forged) run the worker is then asked to join."""
        out = self.root / name
        shutil.copytree(self.parity_dir(), out)
        info = self.load(out, "manifest_env.json")
        info["run"]["token_sha256"] = hashlib.sha256(token.encode()).hexdigest()
        info["run"]["parity_only"] = parity_only
        (out / "manifest_env.json").write_text(json.dumps(info), encoding="utf-8")
        if edit:
            edit(out)
        return out

    def worker(self, name, out, token=None, extra=()):
        env = dict(__import__("os").environ)
        env.pop("BENCH_RUN_TOKEN", None)
        if token is not None:
            env["BENCH_RUN_TOKEN"] = token
        return subprocess.run([sys.executable, str(BENCH), "--worker", name, *self.common(out), *extra],
                              capture_output=True, text=True, env=env)

    def test_direct_workers_without_the_orchestrator_token_are_refused(self):
        out = self.parity_dir()                                   # a perfectly good, finished, passing parity run
        for name in ("parity", "latency", "memory-g", "memory-m"):
            result = self.worker(name, out)
            self.assertNotEqual(result.returncode, 0, name)
            self.assertIn("no run token", result.stderr)
            result = self.worker(name, out, token="guess")
            self.assertNotEqual(result.returncode, 0, name)
            self.assertIn("does not belong to this output directory", result.stderr)
        self.assertFalse((out / "latency_raw.json").exists())

    def test_workers_reject_parity_only_flag(self):
        for name in ("latency", "parity"):
            result = self.worker(name, self.parity_dir(), token="x", extra=["--parity-only"])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must not be given --parity-only", result.stderr)

    def test_stale_parity_from_another_run_is_never_consumed(self):
        out = self.forged_dir("o_stale")                           # token matches, but parity.json is from an older run
        for name in ("latency", "memory-g", "memory-m"):
            result = self.worker(name, out, token="forged-token")
            self.assertNotEqual(result.returncode, 0, name)
            self.assertIn("same run token", result.stderr)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["manifest_env.json", "parity.json", "parity_predictions.npz"])

    def test_parity_only_runs_and_mismatched_runs_cannot_be_measured(self):
        out = self.forged_dir("o_parity_only_run", parity_only=True)
        result = self.worker("latency", out, token="forged-token")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--parity-only", result.stderr)
        out = self.forged_dir("o_other_protocol", edit=lambda d: (d / "manifest_env.json").write_text(
            json.dumps(dict(self.load(d, "manifest_env.json"), run=dict(
                self.load(d, "manifest_env.json")["run"],
                signature=dict(self.load(d, "manifest_env.json")["run"]["signature"], protocol=dict(PROTOCOL, warmup=9))))),
            encoding="utf-8"))
        result = self.worker("latency", out, token="forged-token")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("differ from the verified run", result.stderr)

    def test_cpu_supported_status_cannot_produce_measurement_data(self):
        # a run recorded as supported but on CPU (what a direct `--worker latency --device cpu` would need) is refused
        def edit(d):
            info = self.load(d, "manifest_env.json")
            info["run"]["signature"]["supported"] = True
            (d / "manifest_env.json").write_text(json.dumps(info), encoding="utf-8")
        out = self.forged_dir("o_cpu_supported", edit=edit)
        result = self.worker("latency", out, token="forged-token")
        self.assertNotEqual(result.returncode, 0)                  # signature differs (the worker runs with overrides)
        self.assertFalse((out / "latency_raw.json").exists())

    def test_missing_or_wrong_pretrained_file_and_loader_path_are_refused_early(self):
        missing = self.root / "base_missing_ckpt"
        shutil.copytree(self.base, missing)
        lora = missing / "backbone" / "Lora_vit.py"
        lora.write_text(lora.read_text(encoding="utf-8").replace(repr(str(self.checkpoint)), repr(str(self.root / "other.safetensors"))),
                        encoding="utf-8")
        result = self.cli(self.root / "o_ck1", base=missing)
        self.assertNotEqual(result.returncode, 0)                  # source manifest differs first; the loader check is unit-tested below
        moved = self.checkpoint.with_name("moved.safetensors")
        self.checkpoint.rename(moved)
        try:
            result = self.cli(self.root / "o_ck2")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("pinned pretrained backbone file is missing", result.stderr)
            self.assertFalse((self.root / "o_ck2" / "parity.json").exists())
        finally:
            moved.rename(self.checkpoint)
        self.assertTrue(bench._loads_pinned_checkpoint(self.base / "backbone" / "Lora_vit.py", str(self.checkpoint)))
        self.assertFalse(bench._loads_pinned_checkpoint(self.base / "backbone" / "Lora_vit.py", str(self.root / "other.safetensors")))

    # ---------------------------------------------------------------- input verification
    def test_input_verification_failures(self):
        manifest = json.loads(self.manifest.read_text())
        bad = self.root / "bad_sha.manifest.json"
        bad.write_text(json.dumps(dict(manifest, bundle_sha256="0" * 64)), encoding="utf-8")
        result = self.cli(self.root / "o_v1", manifest=bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256", result.stderr)
        copy_base = self.root / "base_copy"
        shutil.copytree(self.base, copy_base)
        (copy_base / "utils" / "retro.py").write_text("# changed\n" + (copy_base / "utils" / "retro.py").read_text(encoding="utf-8"),
                                                      encoding="utf-8")
        result = self.cli(self.root / "o_v2", base=copy_base)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("source manifest", result.stderr)
        occupied = self.root / "o_v3"
        occupied.mkdir()
        (occupied / "x").write_text("keep", encoding="utf-8")
        result = self.cli(occupied)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to overwrite", result.stderr)
        self.assertEqual((occupied / "x").read_text(), "keep")

    def test_cpu_without_overrides_is_not_a_supported_measurement(self):
        args = ["--base", str(self.base), "--bundle", str(self.bundle), "--manifest", str(self.manifest),
                "--cub-root", str(self.cub), "--out", str(self.root / "o_nocuda"), "--device", "cpu"]
        result = subprocess.run([sys.executable, str(BENCH), *args], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("needs CUDA", result.stderr)


# ----------------------------------------------------------------------------- fast unit tests (no historical tree)
class StubFC(nn.Module):
    """Same math as the historical Multi_lora_etf (all columns valid)."""

    def __init__(self, n_heads, in_dim=16, hidden=12, cols=5):
        super().__init__()
        self.hidden_layer = nn.Linear(in_dim, hidden, bias=False)
        self.mapping_layer = nn.ModuleList(nn.Sequential(nn.ReLU(), nn.Linear(hidden, in_dim)) for _ in range(n_heads))
        self.register_buffer("etf_vec", torch.randn(in_dim, cols))

    def forward(self, x, i):
        x = self.mapping_layer[i](self.hidden_layer(x))
        x = x / torch.norm(x, p=2, dim=1, keepdim=True)
        return nn.functional.linear(x, nn.functional.normalize(self.etf_vec.T, p=2, dim=1)) / 0.1


class StubBackbone(nn.Module):
    def __init__(self, n_heads, in_dim=16):
        super().__init__()
        self.lins = nn.ModuleList(nn.Linear(3 * 4 * 4, in_dim) for _ in range(n_heads))

    def forward(self, x, ids):
        return self.lins[ids[0]](x.flatten(1)), None


class StubNet(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.backbone, self.fc, self._cur_task, self.simple_fc = StubBackbone(n_heads), StubFC(n_heads), n_heads - 1, nn.Linear(1, 1)

    def forward(self, x, loraid):
        return {"logits": torch.cat([self.fc(self.backbone(x, [i])[0], i) for i in range(loraid + 1)], dim=1)}


class UnitTests(unittest.TestCase):
    def test_locked_protocol_and_cli_hides_overrides(self):
        self.assertEqual(bench.PROTOCOL, dict(batch_size=64, warmup=10, blocks=3, block_batches=20))
        text = bench.build_parser().format_help()
        for hidden in ("warmup", "test-overrides", "--worker", "block"):
            self.assertNotIn(hidden, text)
        for shown in ("--base", "--bundle", "--manifest", "--cub-root", "--out", "--parity-only"):
            self.assertIn(shown, text)
        self.assertNotIn("--config", text)                                # config/provenance come from the bundle
        with self.assertRaises(SystemExit):
            bench.build_parser().parse_args([])

    def test_deployed_paths_match_an_independent_float64_per_image_rule(self):
        torch.manual_seed(3)
        n, sizes = 3, [5, 5, 5]
        net = StubNet(n).eval()
        maps = {j: nn.Sequential(nn.ReLU(), nn.Linear(12, 16)) for j in range(n - 1)}
        coeffs = {j: (1.0 + 0.3 * j, -0.2 * j) for j in range(n)}
        rt = bench.Runtime(net, torch.device("cpu"), sizes, maps, coeffs)
        x = torch.randn(23, 3, 4, 4)
        with torch.inference_mode():
            g, (head, cls) = rt.g(x), rt.m(x)
            g_head = rt.head_of(g)
        hidden_layer = copy.deepcopy(net.fc.hidden_layer).double()
        etf = nn.functional.normalize(net.fc.etf_vec.T.double(), dim=1)
        native_maps = [copy.deepcopy(m).double() for m in net.fc.mapping_layer]
        old_maps = {j: copy.deepcopy(m).double() for j, m in maps.items()}
        for i in range(len(x)):
            per_head = []
            for j in range(n):
                hidden = hidden_layer(net.backbone.lins[j](x[i:i + 1].flatten(1)).double())

                def logits(mapping):
                    y = mapping(hidden)
                    return ((y / y.norm()) @ etf.T / 0.1)[0]
                per_head.append((logits(native_maps[j]), logits(old_maps[j]) if j < n - 1 else None))
            native = torch.cat([p[0] for p in per_head])
            self.assertEqual(int(g[i]), int(native.argmax()))
            self.assertEqual(int(g_head[i]), int(native.argmax()) // 5)
            route = int(torch.stack([p[0].max() for p in per_head]).argmax())
            if route == n - 1:
                expected_head = n - 1
            else:
                expected_head = int(torch.stack([coeffs[j][0] * per_head[j][1].max() + coeffs[j][1]
                                                 for j in range(n - 1)]).argmax())
            self.assertEqual(int(head[i]), expected_head)
            self.assertEqual(int(cls[i]), 5 * expected_head + int(per_head[expected_head][0].argmax()))
        self.assertIsNone(net.simple_fc)                                   # training-only head is not resident

    def test_counts_and_comparison_semantics(self):
        sizes = [2, 2]
        labels = np.array([0, 1, 2, 3, 3])
        head = np.array([0, 1, 0, 1, 0])
        cls = np.array([0, 0, 2, 3, 2])
        counts = bench.counts_from(head, cls, labels, sizes)
        self.assertEqual(counts["tasks"], [(1, 1, 2), (2, 1, 3)])
        self.assertEqual(counts["rtcm"], [[1, 1], [2, 1]])
        deployed = (np.array([0, 1, 1]), np.array([3, 4, 5]))
        diff = bench.compare_arrays("x", deployed, (np.array([0, 1, 0]), np.array([3, 4, 5])), [10, 11, 12])
        self.assertEqual((diff["head_mismatches"], diff["class_mismatches"], diff["first_mismatching_image_ids"]), (1, 0, [12]))

    def test_alternating_blocks_sync_around_every_timed_batch(self):
        events, now = [], [0.0]

        def clock():
            now[0] += 1.0
            events.append("clock")
            return now[0]

        def fake_sync(device):
            events.append("sync")

        def arm(name):
            def fn(x):
                events.append(name)
                return torch.zeros(len(x), dtype=torch.long)
            return fn

        batches = [torch.zeros(4, 1) for _ in range(2 + 3 * 2)]
        raw = bench.timed_blocks({"G": arm("G"), "M": arm("M")}, batches, dict(warmup=2, blocks=3, block_batches=2),
                                 torch.device("cpu"), fake_sync, clock)
        self.assertEqual([b["order"] for b in raw["blocks"]], [["G", "M"], ["M", "G"], ["G", "M"]])
        self.assertEqual([b["batch_indices"] for b in raw["blocks"]], [[2, 3], [4, 5], [6, 7]])
        self.assertEqual(len(raw["warmup_seconds"]["G"]), 2)
        timed = [i for i, e in enumerate(events) if e in ("G", "M")]
        for i in timed:                                                    # sync, clock, arm, sync, clock
            self.assertEqual(events[i - 2:i], ["sync", "clock"])
            self.assertEqual(events[i + 1:i + 3], ["sync", "clock"])
        self.assertTrue(all(abs(s - 1.0) < 1e-9 for b in raw["blocks"] for s in b["G_seconds"] + b["M_seconds"]))
        summary = bench.summarize_latency(raw, 4)
        self.assertAlmostEqual(summary["arms"]["G"]["ms_per_batch"]["mean"], 1000.0)
        self.assertAlmostEqual(summary["arms"]["G"]["ms_per_batch"]["sd"], 0.0)
        self.assertAlmostEqual(summary["arms"]["M"]["images_per_s"]["mean"], 4.0)
        self.assertEqual(len(summary["paired_blocks"]), 3)

    def test_latency_rejects_a_wrong_output(self):
        batches = [torch.zeros(4, 1) for _ in range(3)]
        bad = lambda x: torch.zeros(len(x))                               # float, not a class index
        good = lambda x: torch.zeros(len(x), dtype=torch.long)
        with self.assertRaises(RuntimeError):
            bench.timed_blocks({"G": good, "M": bad}, batches, dict(warmup=1, blocks=1, block_batches=1), torch.device("cpu"))

    def test_trace_is_confined_and_requires_the_historical_capture_point(self):
        def evaluate(variants):
            for v in variants:
                head = np.array([1, 2, 3])
                cls_pred = head * 10 + (1 if v == "b" else 0)
                ok_tp = head == head
            return "result"

        def helper(a):
            return a + 1

        class Noisy:
            pass

        # a toy with the historical statement shape: the marker line is found in the real source form
        source_marker = bench.EVAL_MARKER
        self.assertEqual(source_marker, "ok_tp = head == tg_task")
        with self.assertRaises(RuntimeError):
            bench.EvalTrace(evaluate)                                      # marker absent -> refuse (wrong base)

        def evaluate2(variants, tg_task):
            for v in variants:
                head = np.array([1, 2, 3])
                cls_pred = head * 10 + (1 if v == "b" else 0)
                ok_tp = head == tg_task
            return "result"

        tracer = bench.EvalTrace(evaluate2)
        self.assertEqual(tracer.run(lambda: evaluate2(["a", "b"], np.array([1, 2, 3]))), "result")
        self.assertEqual(sorted(tracer.captured), ["a", "b"])
        self.assertEqual(tracer.captured["b"][1].tolist(), [11, 21, 31])
        self.assertIsNone(sys.gettrace())                                  # tracing switched off afterwards

        def heavy(a):
            for _ in range(200):
                a += 1
            return a

        def evaluate3(variants, tg_task):
            heavy(0)                                                       # a callee with ~400 executable line events
            return evaluate2(variants, tg_task)

        confined = bench.EvalTrace(evaluate2)
        confined.run(lambda: evaluate3(["a"], np.array([1, 2, 3])))        # evaluate2 frame traced, evaluate3/heavy not
        self.assertLess(confined.events, 40)
        with self.assertRaises(RuntimeError):                               # a variant captured twice is refused
            tracer.run(lambda: evaluate2(["a"], np.array([1, 2, 3])))
        self.assertIsNone(sys.gettrace())

    def test_data_verification_and_historical_sample_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cub"
            make_fake_cub(root)
            data_inputs = independent_data_inputs(root)
            ctx = type("C", (), {})()
            ctx.drv, ctx.cub_root, ctx.spec = driver, root, SPEC
            bundle = dict(provenance=dict(data_inputs=data_inputs))
            info = bench.verify_cub(ctx, bundle)
            self.assertEqual(info["file_manifest_sha256"], data_inputs["file_manifest_sha256"])
            order = np.random.RandomState(1996).permutation(N_CLASSES).tolist()
            _, rels, labels, ids = bench.ordered_test_samples(ctx, order)
            # independent construction: ImageFolder order, mapped labels, class-by-class selection
            from torchvision import datasets
            split = dict(line.split() for line in (root / "train_test_split.txt").read_text().splitlines())
            tests = {rel for key, rel in (l.split() for l in (root / "images.txt").read_text().splitlines()) if split[key] == "0"}
            imgs = [(Path(p).relative_to(root / "images").as_posix(), l) for p, l in datasets.ImageFolder(str(root / "images")).imgs]
            imgs = [(p, order.index(l)) for p, l in imgs if p in tests]
            expected = [p for c in range(N_CLASSES) for p, l in imgs if l == c]
            self.assertEqual(rels, expected)
            self.assertEqual(labels.tolist(), list(range(N_CLASSES)))     # one test image per class, class by class
            self.assertEqual(len(set(ids)), N_CLASSES)
            victim = root / "images" / rels[5]
            victim.write_bytes(victim.read_bytes() + b"\0")
            with self.assertRaises(RuntimeError):
                bench.verify_cub(ctx, bundle)
            victim_split = root / "train_test_split.txt"
            victim_split.write_text(victim_split.read_text().replace("2 0", "2 1", 1), encoding="utf-8")
            with self.assertRaises((RuntimeError, ValueError)):
                bench.verify_cub(ctx, bundle)

    def test_precision_settings_come_from_the_manifest_environment(self):
        saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision(),
                 torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        try:
            env = dict(tf32_matmul=False, tf32_cudnn=True, float32_matmul_precision="highest",
                       cudnn_deterministic=True, cudnn_benchmark=False)
            info = bench.apply_precision(env)
            self.assertEqual(info["requested"], env)
            self.assertEqual(info["active"], env)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[:2]
            torch.set_float32_matmul_precision(saved[2])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[3:]


if __name__ == "__main__":
    unittest.main()
