"""Regression tests for the CUB Round 3 seed-1996 export rerun (tools/export_cub_round3_checkpoint.py + notebook CELL 10).

Independent of the current learner: the driver is exercised against the REAL historical 4fd00af architecture
(extracted with `git archive`, offline checkpoint constructor patched) in subprocesses, with only the evaluation
and the training loop replaced by deterministic fakes.  Run: python -m unittest GOD/tests/test_export_cub_round3.py
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"
DRIVER = TOOLS / "export_cub_round3_checkpoint.py"
REVISION = "4fd00af679240f781db3ad8b017dc891190cda39"
RAW_LOG = REPO / "hinam_log" / "New" / "18_12_26" / "retrogod_cub_round3_s1996.txt"
NOTEBOOK = REPO / "ipynb" / "fork-of-god-official.ipynb"

_spec = importlib.util.spec_from_file_location("export_cub_round3_checkpoint", DRIVER)
driver = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = driver
_spec.loader.exec_module(driver)


def _git_archive(dest):
    try:
        archive = subprocess.run(["git", "archive", REVISION, "GOD"], cwd=REPO, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest)
    return True


FAKE_RETRO_TAIL = '''

# ---- test double appended by the regression test: stands in for the data-dependent evaluation ----
import json as _json
import logging as _logging
import os as _os


def _fake_rg_evaluate(self, t, variants, maps, calib):
    with open(_os.environ["FAKE_EVAL_LOG"], "a") as handle:
        handle.write(f"{t}\\n")
    if t == int(_os.environ["FAKE_LAST"]):
        counts = _json.load(open(_os.environ["FAKE_EVAL_COUNTS"]))
        for arm in ("r0", "m1gate"):
            for true, (c, r, n) in enumerate(counts[arm]["tasks"]):
                _logging.info("[RTASK] stage=%d arm=%s true=%d correct=%d routed=%d n=%d", t, arm, true, c, r, n)
            for true, row in enumerate(counts[arm]["rtcm"]):
                _logging.info("[RTCM] task=%d variant=%s true=%d: %s", t, arm, true, " ".join(map(str, row)))


RetroMixin._rg_evaluate = _fake_rg_evaluate
'''

FAKE_MAIN = '''
import copy, json, logging, os, sys
import numpy as np
import torch
from torch import nn
from utils.inc_net import IncrementalNet_ETF_mutli_lora
import utils.retro_learner as RL


class DM:
    def __init__(self, meta, nb_tasks):
        self.nb_tasks, self.nb_classes = nb_tasks, 200
        self._class_order = np.array(meta["class_order"])
        self._train_targets = np.repeat(np.arange(200), meta["train_counts"])
        self._test_targets = np.repeat(np.arange(200), meta["test_counts"])

    def get_task_size(self, u):
        return 20


def main():
    cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(sys.stdout)])
    last = int(os.environ["FAKE_LAST"])
    meta = json.load(open(os.environ["FAKE_META"]))
    args = dict(cfg)
    args["device"] = [torch.device("cpu")]
    torch.manual_seed(0)
    net = IncrementalNet_ETF_mutli_lora(args, True)

    class Learner(RL.RetroMixin):
        pass

    learner = Learner.__new__(Learner)
    learner._network, learner.data_manager = net, DM(meta, last + 1)
    for t in range(last + 1):
        net.backbone.add_task()
        net._cur_task += 1
        if t == 0:
            net.update_simplefc(200)
            net.update_fc(20, args["hidden"], 20)
        else:
            net.backbone.unfreeze_lora([t], args["free"])
        net.fc.add_task_layer()
        with torch.no_grad():
            for blk in net.backbone.blocks:
                blk.attn.q_proj.lora_Bs[-1].normal_()
            net.fc.mapping_layer[-1][1].weight.add_(0.01 * t)
        if os.environ.get("FAKE_FAIL_AT") == str(t):
            raise RuntimeError("simulated trainer failure")
        maps = {j: net.fc.mapping_layer[j] for j in range(t + 1)}
        m1 = {j: copy.deepcopy(maps[j]) for j in range(t)}
        for j, module in m1.items():
            with torch.no_grad():
                module[1].weight.add_(0.5 + j)
        m1[t] = maps[t]
        calib = {"r0": None, "m1": {j: (1.0 + j, -0.25 * j) for j in range(t + 1)}}
        learner._rg_evaluate(t, ["r0", "m1gate"], {"r0": maps, "m1": m1}, calib)
    if os.environ.get("FAKE_FAIL_AFTER"):
        raise RuntimeError("simulated failure after the last evaluation")
'''

HARNESS = '''
import json, sys
sys.path.insert(0, sys.argv[1])
import export_cub_round3_checkpoint as d
pins = json.load(open(sys.argv[2]))
pins["totals"] = {k: tuple(v) for k, v in pins["totals"].items()}
allowed = sys.argv[7] if len(sys.argv) > 7 else None
print("PUBLISHED", d.run_export(sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], pins=pins, allowed_root=allowed))
'''


def _counts(sizes, margin):
    out = {}
    for arm, (miss, wrong) in margin.items():
        tasks, rtcm = [], []
        for true, n in enumerate(sizes):
            routed = n - miss
            tasks.append([routed - wrong, routed, n])
            row = [0] * len(sizes)
            row[true] = routed
            row[(true + 1) % len(sizes)] = n - routed
            rtcm.append(row)
        out[arm] = {"tasks": tasks, "rtcm": rtcm}
    return out


@unittest.skipUnless(RAW_LOG.is_file(), "the raw reference log is not present")
class DriverUnitTests(unittest.TestCase):
    def test_raw_reference_log_is_pinned_and_gives_the_historical_counts(self):
        self.assertEqual(driver.sha256_file(RAW_LOG), driver.PINS["reference_log_sha256"])
        text = RAW_LOG.read_text(encoding="utf-8", errors="replace")
        counts = driver.parse_counts(text.splitlines(), 9, 10)
        driver.check_totals(counts, driver.PINS, "reference")
        self.assertEqual({a: (sum(c for c, _, _ in counts[a]["tasks"]), sum(r for _, r, _ in counts[a]["tasks"]))
                          for a in counts}, {"r0": (4520, 4529), "m1gate": (4540, 4566)})
        self.assertEqual(sum(n for _, _, n in counts["r0"]["tasks"]), 5794)
        meta = driver.parse_reference_meta(text)
        self.assertEqual(meta["provenance"]["source_sha256"], driver.PINS["source_sha256"])
        self.assertEqual(meta["provenance"]["checkpoint_sha256"], driver.PINS["checkpoint_sha256"])

    def test_compare_counts_reports_a_single_count_or_rtcm_change(self):
        text = RAW_LOG.read_text(encoding="utf-8", errors="replace")
        expected = driver.parse_counts(text.splitlines(), 9, 10)
        self.assertEqual(driver.compare_counts(expected, expected), [])
        import copy
        for key, edit in (("tasks", lambda a: a["tasks"].__setitem__(3, (a["tasks"][3][0] + 1,) + a["tasks"][3][1:])),
                          ("rtcm", lambda a: a["rtcm"][4].__setitem__(0, a["rtcm"][4][0] + 1))):
            changed = copy.deepcopy(expected)
            edit(changed["m1gate"])
            self.assertEqual(len(driver.compare_counts(expected, changed)), 1, key)

    def test_environment_metadata_is_loadable_with_weights_only(self):
        import torch
        env = driver.environment()
        for key in ("torch", "numpy", "timm", "python", "cuda", "cudnn", "gpu"):
            if env.get(key) is not None:
                self.assertIn(type(env[key]), (str, int), key)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env.pt"
            torch.save({"environment": env, "version": torch.__version__.__class__ is str}, path)
            self.assertEqual(torch.load(path, weights_only=True)["environment"], env)


@unittest.skipUnless(RAW_LOG.is_file(), "the raw reference log is not present")
class DriverExportTests(unittest.TestCase):
    """Real 4fd00af architecture; evaluation and training loop faked; everything runs in fresh subprocesses."""

    SIZES = [2000, 2000, 1794]

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        if not _git_archive(cls.root / "hist"):
            cls.tmp.cleanup()
            raise unittest.SkipTest(f"git revision {REVISION} is not available")
        cls.base = cls.root / "hist" / "GOD"
        lora = cls.base / "backbone" / "Lora_vit.py"
        lora.write_text(lora.read_text(encoding="utf-8").replace("pretrained=True", "pretrained=False"), encoding="utf-8")
        linears = cls.base / "backbone" / "linears.py"
        linears.write_text(linears.read_text(encoding="utf-8").replace(
            "from timm.models.layers.weight_init import trunc_normal_", "from timm.layers import trunc_normal_"), encoding="utf-8")
        learner = cls.base / "utils" / "retro_learner.py"
        learner.write_text(learner.read_text(encoding="utf-8") + FAKE_RETRO_TAIL, encoding="utf-8")
        (cls.base / "main.py").write_text(FAKE_MAIN, encoding="utf-8")
        cls.checkpoint = cls.root / "weights.safetensors"
        cls.checkpoint.write_bytes(b"fake backbone")
        (cls.root / "harness.py").write_text(HARNESS, encoding="utf-8")

        text = RAW_LOG.read_text(encoding="utf-8", errors="replace")
        real = driver.parse_reference_meta(text)
        full = dict(real["provenance"]["full_config"])
        prov = dict(real["provenance"], checkpoint=str(cls.checkpoint), tasks=3,
                    checkpoint_sha256=driver.sha256_file(cls.checkpoint),
                    source_sha256=driver.source_manifest_sha256(cls.base), full_config=full)
        cls.cfg = dict(full, rg_provenance=prov)
        cls.config = cls.root / "config.json"
        cls.config.write_text(json.dumps(cls.cfg), encoding="utf-8")
        cls.meta = dict(class_order=real["class_order"], train_counts=real["train_counts"],
                        test_counts=real["test_counts"], provenance=prov)
        cls.counts = _counts(cls.SIZES, {"r0": (10, 3), "m1gate": (6, 1)})
        lines = ["2026-12-19 00:00:00,000 [retro_learner.py] => [R1META] " + json.dumps(cls.meta)]
        for arm, data in cls.counts.items():
            for true, (c, r, n) in enumerate(data["tasks"]):
                lines.append(f"[retro_learner.py] => [RTASK] stage=2 arm={arm} true={true} correct={c} routed={r} n={n}")
            for true, row in enumerate(data["rtcm"]):
                lines.append(f"[retro_learner.py] => [RTCM] task=2 variant={arm} true={true}: {' '.join(map(str, row))}")
        cls.reference = cls.root / "reference.txt"
        cls.reference.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cls.pins = dict(
            revision=REVISION, source_sha256=prov["source_sha256"], checkpoint_sha256=prov["checkpoint_sha256"],
            reference_log_sha256=driver.sha256_file(cls.reference), seed=1996, nb_tasks=3, n_test=5794,
            totals={arm: [sum(c for c, _, _ in d["tasks"]), sum(r for _, r, _ in d["tasks"])]
                    for arm, d in cls.counts.items()})
        cls.pins_file = cls.root / "pins.json"
        cls.pins_file.write_text(json.dumps(cls.pins), encoding="utf-8")
        cls.meta_file = cls.root / "meta.json"
        cls.meta_file.write_text(json.dumps(cls.meta), encoding="utf-8")
        cls.counts_file = cls.root / "counts.json"
        cls.counts_file.write_text(json.dumps(cls.counts), encoding="utf-8")
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_export(self, *, out=None, env=None, counts=None, config=None, allowed=None, pins=None, cwd=None):
        type(self).n += 1
        out = out or self.root / f"out{self.n}" / "export"
        evals = self.root / f"evals{self.n}.txt"
        counts_file = self.counts_file
        if counts is not None:
            counts_file = self.root / f"counts{self.n}.json"
            counts_file.write_text(json.dumps(counts), encoding="utf-8")
        pins_file = self.pins_file
        if pins is not None:
            pins_file = self.root / f"pins{self.n}.json"
            pins_file.write_text(json.dumps(pins), encoding="utf-8")
        environment = dict(os.environ, FAKE_EVAL_LOG=str(evals), FAKE_LAST="2", FAKE_META=str(self.meta_file),
                           FAKE_EVAL_COUNTS=str(counts_file), PYTHONIOENCODING="utf-8")
        environment.update(env or {})
        command = [sys.executable, str(self.root / "harness.py"), str(TOOLS), str(pins_file), str(self.base),
                   str(config or self.config), str(self.reference), str(out)]
        if allowed is not None:
            command.append(str(allowed))
        result = subprocess.run(command, capture_output=True, text=True, env=environment, cwd=cwd or self.root)
        return result, Path(out), evals

    def assertNothingPublished(self, out):
        self.assertFalse(Path(out).exists())
        leftovers = list(Path(out).parent.glob(Path(out).name + ".staging-*")) if Path(out).parent.exists() else []
        self.assertEqual(leftovers, [])

    def test_success_publishes_a_strictly_reloadable_bundle_after_one_evaluation_per_stage(self):
        import torch
        result, out, evals = self.run_export()
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
        self.assertEqual(evals.read_text().split(), ["0", "1", "2"])           # original evaluation once per stage
        manifest = json.loads((out / driver.MANIFEST_NAME).read_text())
        self.assertEqual(manifest["bundle_sha256"], driver.sha256_file(out / driver.BUNDLE_NAME))
        self.assertIn("not a per-image claim", manifest["parity_scope"])
        self.assertEqual(self.pins["revision"], manifest["pins"]["revision"])
        bundle = torch.load(out / driver.BUNDLE_NAME, map_location="cpu", weights_only=True)
        self.assertEqual(bundle["topology"]["n_lora"], 3)
        self.assertEqual(bundle["topology"]["cur_task"], 2)
        self.assertEqual(bundle["topology"]["select"], 9)
        self.assertEqual(sorted(bundle["m1"]["maps"], key=int), ["0", "1"])                   # nine in the real run (10 heads)
        self.assertEqual(sorted(bundle["m1"]["coefficients"], key=int), ["0", "1", "2"])
        self.assertEqual(bundle["m1"]["coefficients"]["1"], [2.0, -0.25])
        for block in bundle["topology"]["blocks"]:
            for spec in block.values():
                self.assertEqual((spec["n_lora"], spec["n_lora_B"], len(spec["task_scalings"])), (3, 3, 3))
                self.assertTrue(spec["ns_A_none"] and spec["ns_B_none"])
        self.assertEqual(sum(1 for k in bundle["network_state"] if "mapping_layer" in k and k.endswith("1.weight")), 3)
        self.assertEqual(bundle["parity"]["totals"], {a: list(t) for a, t in self.pins["totals"].items()})
        self.assertEqual(bundle["class_metadata"]["class_order"], self.meta["class_order"])
        self.assertEqual(bundle["environment"]["torch"], str(torch.__version__))
        self.assertTrue(all(isinstance(v, torch.Tensor) and not v.is_cuda for v in bundle["network_state"].values()))
        # fresh-process strict reload with the historical classes (also done inside the driver before publishing)
        verify = subprocess.run([sys.executable, str(DRIVER), "--verify", str(out), "--base", str(self.base)],
                                capture_output=True, text=True)
        self.assertEqual(verify.returncode, 0, verify.stderr[-3000:])
        self.assertEqual(json.loads(verify.stdout.strip().splitlines()[-1])["m1_refit_heads"], 2)
        self.assertEqual(list(out.parent.glob("export.staging-*")), [])

    def test_failed_parity_never_publishes(self):
        for arm, edit in (("m1gate", lambda c: c["tasks"][1].__setitem__(0, c["tasks"][1][0] + 1)),
                          ("r0", lambda c: (c["rtcm"][0].__setitem__(1, c["rtcm"][0][1] - 1),   # same row sum and diagonal,
                                           c["rtcm"][0].__setitem__(2, c["rtcm"][0][2] + 1)))):    # different confusion
            with self.subTest(arm=arm):
                import copy
                counts = copy.deepcopy(self.counts)
                edit(counts[arm])
                result, out, _ = self.run_export(counts=counts)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("differ", result.stderr)
                self.assertNothingPublished(out)

    def test_trainer_failure_never_publishes(self):
        for when in ({"FAKE_FAIL_AT": "1"}, {"FAKE_FAIL_AT": "2"}, {"FAKE_FAIL_AFTER": "1"}):
            with self.subTest(when=when):
                result, out, _ = self.run_export(env=when)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("simulated", result.stderr)
                self.assertNothingPublished(out)

    def test_unfinished_stage_sequence_never_publishes(self):
        result, out, _ = self.run_export(env={"FAKE_LAST": "1"})        # the run ends after stage 1 of 3
        self.assertNotEqual(result.returncode, 0)
        self.assertNothingPublished(out)

    def test_existing_output_and_unsafe_relative_or_outside_paths_are_refused(self):
        existing = self.root / "already"
        existing.mkdir()
        result, _, evals = self.run_export(out=existing)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing", result.stderr)
        self.assertFalse(evals.exists())                                 # nothing was trained
        allowed = self.root / "allowed"
        allowed.mkdir()
        result, out, evals = self.run_export(out=self.root / "elsewhere" / "export", allowed=allowed)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be a directory under", result.stderr)
        self.assertFalse(evals.exists())
        # a relative --out is resolved against the launch directory, not against the GOD tree the driver chdirs into
        result, _, _ = self.run_export(out=Path("rel") / "export", cwd=allowed, allowed=allowed)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertTrue((allowed / "rel" / "export" / driver.BUNDLE_NAME).is_file())
        self.assertFalse((self.base / "rel").exists())

    def test_inputs_are_proved_against_the_pinned_reference_before_training(self):
        def run(config_edit=None, pins_edit=None, base_edit=None):
            cfg = json.loads(self.config.read_text())
            if config_edit:
                config_edit(cfg)
            path = self.root / "tampered.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            pins = json.loads(self.pins_file.read_text())
            if pins_edit:
                pins_edit(pins)
            return self.run_export(config=path, pins=pins)
        cases = {
            "config differs from R1META full_config": lambda c: c.update(rg_epochs=6),
            "provenance full_config edited consistently": lambda c: (c.update(batch_size=47),
                                                                    c["rg_provenance"]["full_config"].update(batch_size=47)),
            "provenance data hash": lambda c: c["rg_provenance"]["data_inputs"].update(split_sha256="0" * 64),
            "wrong class order hash": lambda c: c["rg_provenance"].update(class_order_sha256="0" * 64),
            "wrong seed": lambda c: c.update(seed=[1997]),
            "wrong source hash": lambda c: c["rg_provenance"].update(source_sha256="0" * 64),
        }
        for label, edit in cases.items():
            with self.subTest(label):
                result, out, evals = run(config_edit=edit)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(evals.exists())
                self.assertNothingPublished(out)
        with self.subTest("pinned weights differ"):
            result, out, evals = run(pins_edit=lambda p: p.update(checkpoint_sha256="0" * 64))
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(evals.exists())
        with self.subTest("pinned log hash differs"):
            result, out, evals = run(pins_edit=lambda p: p.update(reference_log_sha256="0" * 64))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("reference log", result.stderr)

    def test_tampered_bundle_fails_fresh_process_reload(self):
        import torch
        result, out, _ = self.run_export()
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        copy = self.root / "tampered_export"
        shutil.copytree(out, copy)
        path = copy / driver.BUNDLE_NAME
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        key = next(k for k in bundle["network_state"] if "lora_As" in k)
        bundle["network_state"][key] = bundle["network_state"][key] + 1
        torch.save(bundle, path)
        manifest = json.loads((copy / driver.MANIFEST_NAME).read_text())
        manifest["bundle_sha256"] = driver.sha256_file(path)                 # even with a consistent file hash
        (copy / driver.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        verify = subprocess.run([sys.executable, str(DRIVER), "--verify", str(copy), "--base", str(self.base)],
                                capture_output=True, text=True)
        self.assertNotEqual(verify.returncode, 0)
        self.assertIn("digest", verify.stderr)


@unittest.skipUnless(NOTEBOOK.is_file(), "the ignored notebook is not present")
class Round3ExportLauncherTests(unittest.TestCase):
    """CELL 5 config generation and CELL 10 launcher with subprocess mocked (no Kaggle, no GPU)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        cls.base = root / "GOD"
        cls.data = root / "data"
        (cls.base / "utils").mkdir(parents=True)
        (cls.base / "utils" / "retro_learner.py").write_text("# [RFORGET]\n", encoding="utf-8")
        (cls.base / "main.py").write_text("# main\n", encoding="utf-8")
        cls.code_input = root / "god-code"
        cls.code_input.mkdir()
        (cls.code_input / "export_cub_round3_checkpoint.py").write_text("# driver\n", encoding="utf-8")
        (cls.code_input / "retrogod_cub_round3_s1996.txt").write_bytes(b"reference\n")
        cls.checkpoint = root / "weights.safetensors"
        cls.checkpoint.write_bytes(b"fake checkpoint")
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]

        def cell(label):
            return next("".join(c["source"]) for c in cells if any(s.startswith(f"# CELL {label}") for s in c["source"][:3]))
        cls.cell5, cls.cell10 = cell("5"), cell("10")
        cls.cell5_globals = {"BASE_EXEC_DIR": str(cls.base)}
        with patch("builtins.print"):
            exec(cls.cell5, cls.cell5_globals)
        cls.source_sha = cls.manifest(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def manifest(base):
        return driver.source_manifest_sha256(base)

    def pinned_source(self, **replace):
        values = {
            "ROUND3_EXPORT_CHECKPOINT_SHA256": hashlib.sha256(b"fake checkpoint").hexdigest(),
            "ROUND3_EXPORT_SOURCE_SHA256": self.source_sha,
            "ROUND3_EXPORT_REFERENCE_LOG_SHA256": hashlib.sha256(b"reference\n").hexdigest(),
        }
        values.update(replace)
        source = self.cell10
        for name, value in values.items():
            old = next(line for line in source.splitlines() if line.startswith(name + " = "))
            source = source.replace(old, f'{name} = "{value}"')
        source = source.replace('ROUND3_EXPORT_WEIGHTS = "/kaggle/input/datasets/hinam74/vit-base-weights/model.safetensors"',
                                f'ROUND3_EXPORT_WEIGHTS = {str(self.checkpoint)!r}')
        source = source.replace('ROUND3_EXPORT_OUT = "/kaggle/working/cub_round3_s1996_export"',
                                f'ROUND3_EXPORT_OUT = {str(self.root / "export")!r}')
        return source.replace("data_inputs = round3_official_cub(cub_original, cub)", "data_inputs = {'split': 'official'}")

    def namespace(self, **extra):
        ns = dict(self.cell5_globals)
        ns.update(BASE_EXEC_DIR=str(self.base), TIER="paper", N_TASKS=10, VIT_VARIANT="in1k", w=str(self.checkpoint),
                  DATA_DIR=str(self.data), CODE_INPUT=str(self.code_input), EXPS_DIR=str(self.base / "exps"),
                  _find_cub_original=lambda: str(self.root / "cub"), _extract_cub_archive=lambda: None)
        ns.update(extra)
        return ns

    def launch(self, ns, source=None):
        with patch("subprocess.run") as run, patch("shutil.which", return_value=None), patch("builtins.print"):
            exec(source or self.pinned_source(), ns)
        return run

    def test_cell5_still_generates_the_frozen_round3_seed_1996_config(self):
        cfg = json.loads((self.base / "exps" / "cub_paper_rg_round3_T10_s1996.json").read_text())
        self.assertEqual((cfg["seed"], cfg["prefix"], cfg["rg_round3"], cfg["rg_score_only"]), ([1996], "rg_round3", True, True))

    def test_exactly_one_export_launch_even_with_stale_state(self):
        stale = [{}, {"STAGE": "4C", "DS": "cars"}, {"STAGE": "ROUND3", "DS": "cub", "ROUND3_SEED": 1997},
                 {"STAGE": "P0", "DS": "imagenetr"}, {"STAGE": "4B", "STAGE4B_MODE": "e2"}, {"STAGE": ""}, {"STAGE": None},
                 {"STAGE": "ROUND3_EXPORT", "DS": "cub"}, {"STAGE4C_SEED": 1994, "DS": "cifar100"}]
        for state in stale:
            with self.subTest(stale=state):
                ns = self.namespace(**state)
                config = self.base / "exps" / "cub_paper_rg_round3_T10_s1996.json"
                run = self.launch(ns)
                self.assertEqual(run.call_count, 1)
                args, kwargs = run.call_args
                command = args[0]
                self.assertEqual(command[1], str(self.code_input / "export_cub_round3_checkpoint.py"))
                self.assertEqual(command[2:], ["--base", str(self.base), "--config", str(config),
                                               "--reference-log", str(self.code_input / "retrogod_cub_round3_s1996.txt"),
                                               "--out", str(self.root / "export")])
                self.assertNotIn("main.py", command)
                self.assertEqual((kwargs["cwd"], kwargs["check"]), (str(self.base), True))
                self.assertEqual((ns["DS"], ns["STAGE"]), ("cub", "ROUND3_EXPORT"))
                prov = json.loads(config.read_text())["rg_provenance"]
                self.assertEqual((prov["dataset"], prov["seed"], prov["tasks"], prov["mode"], prov["checkpoint_variant"]),
                                 ("cub", 1996, 10, "All", "in1k"))
                self.assertEqual(prov["source_sha256"], self.source_sha)
                self.assertEqual(prov["full_config"]["seed"], [1996])
                self.assertFalse(hasattr(ns.get("prepare_4c"), "__call__"))
                self.assertNotIn("prepare_round3", ns)

    def test_launcher_has_only_the_export_active_and_all_earlier_rounds_archived(self):
        import ast
        top = ast.parse(self.cell10).body
        names = {t.id for n in top if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        names |= {n.name for n in top if isinstance(n, ast.FunctionDef)}
        self.assertEqual(names, {"DS", "STAGE", "ROUND3_EXPORT_SEED", "ROUND3_EXPORT_REVISION",
                                 "ROUND3_EXPORT_CHECKPOINT_SHA256", "ROUND3_EXPORT_SOURCE_SHA256",
                                 "ROUND3_EXPORT_REFERENCE_LOG_SHA256", "ROUND3_EXPORT_WEIGHTS", "ROUND3_EXPORT_OUT",
                                 "ROUND3_EXPORT_DRIVER", "ROUND3_EXPORT_LOG", "round3_official_cub",
                                 "prepare_round3_export", "launch_round3_export"})
        for marker in ("prepare_4c", 'STAGE == "4C"', "STAGE4C_", "prepare_round1", "prepare_round2", "prepare_round3(",
                       'STAGE == "P0"', "prepare_4b", 'STAGE == "ROUND3"', "main.py"):
            for number, line in enumerate(self.cell10.splitlines(), 1):
                if marker in line:
                    self.assertTrue(line.lstrip().startswith("#"), f"active prior-round line {number}: {line}")
        for text in ("def prepare_4c", "def round3_official_cub", "def prepare_round3(", "def prepare_4b"):
            self.assertIn("# " + text, self.cell10)

    def test_archived_text_is_retained_exactly(self):
        backup = NOTEBOOK.parent / (NOTEBOOK.name + ".bak_20261219_r3export")
        if not backup.is_file():
            self.skipTest("pre-export notebook backup is not present")
        original = "".join(json.loads(backup.read_text(encoding="utf-8"))["cells"][9]["source"])
        head, block4c = original.split("# ===== 4C | C1(b)", 1)
        self.assertTrue(self.cell10.startswith(head))
        archived = self.cell10[len(head):].split("\n", 1)[1].split("\n\n# ===== ROUND3 EXPORT", 1)[0]
        recovered = "\n".join("" if line == "#" else line[2:] for line in archived.splitlines())
        self.assertEqual(recovered.strip(), ("# ===== 4C | C1(b)" + block4c).strip())

    def test_invalid_inputs_never_launch(self):
        cases = {
            "wrong tier": (self.namespace(TIER="full"), None, ValueError),
            "wrong tasks": (self.namespace(N_TASKS=5), None, ValueError),
            "wrong variant": (self.namespace(VIT_VARIANT="in21k"), None, ValueError),
            "alternate weights path": (self.namespace(w=str(self.root / "other.safetensors")), None, ValueError),
            "source manifest": (self.namespace(), self.pinned_source(ROUND3_EXPORT_SOURCE_SHA256="0" * 64), ValueError),
            "checkpoint hash": (self.namespace(), self.pinned_source(ROUND3_EXPORT_CHECKPOINT_SHA256="0" * 64), ValueError),
            "reference log hash": (self.namespace(), self.pinned_source(ROUND3_EXPORT_REFERENCE_LOG_SHA256="0" * 64), ValueError),
            "no CUB": (self.namespace(_find_cub_original=lambda: None), None, FileNotFoundError),
        }
        (self.root / "other.safetensors").write_bytes(b"fake checkpoint")
        for label, (ns, source, error) in cases.items():
            with self.subTest(label):
                with patch("subprocess.run") as run, patch("shutil.which", return_value=None), patch("builtins.print"):
                    with self.assertRaises(error):
                        exec(source or self.pinned_source(), ns)
                run.assert_not_called()
        missing = self.code_input / "retrogod_cub_round3_s1996.txt"
        backup = missing.read_bytes()
        missing.unlink()
        try:
            with self.assertRaises(FileNotFoundError), patch("subprocess.run") as run, patch("builtins.print"):
                exec(self.pinned_source(), self.namespace())
            run.assert_not_called()
        finally:
            missing.write_bytes(backup)
        (self.root / "export").mkdir(exist_ok=True)
        try:
            with self.assertRaises(FileExistsError), patch("subprocess.run") as run, patch("builtins.print"):
                exec(self.pinned_source(), self.namespace())
            run.assert_not_called()
        finally:
            (self.root / "export").rmdir()
        config = self.base / "exps" / "cub_paper_rg_round3_T10_s1996.json"
        original = config.read_text()
        cfg = json.loads(original)
        cfg["rg_epochs"] = 6
        config.write_text(json.dumps(cfg))
        try:
            with self.assertRaises(ValueError), patch("subprocess.run") as run, patch("builtins.print"):
                exec(self.pinned_source(), self.namespace())
            run.assert_not_called()
        finally:
            config.write_text(original)


if __name__ == "__main__":
    unittest.main()
