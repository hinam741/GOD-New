"""CPU regressions for the RetroGOD P0 and pilot variants."""

import json
import random
import re
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from timm.models.layers.weight_init import trunc_normal_
except ModuleNotFoundError:
    from timm.layers import trunc_normal_

    weight_init = ModuleType("timm.models.layers.weight_init")
    weight_init.trunc_normal_ = trunc_normal_
    sys.modules[weight_init.__name__] = weight_init

from models.GOD import Learner
from backbone.linears import Multi_lora_etf
from utils.retro_learner import RetroMixin


class ProbeDataset(Dataset):
    def __len__(self):
        return 128

    def __getitem__(self, i):
        return 1000 + i, torch.tensor([float(i), 1.0]), 0


class ProbeBackbone(nn.Module):
    shift = 0.0

    def forward(self, x, heads):
        return x + self.shift, None


class RetroP0Tests(unittest.TestCase):
    def setUp(self):
        self.learner = RetroMixin()
        self.learner.args = {"seed": 1993, "batch_size": 32, "retro": True}
        self.learner._device = "cpu"
        self.learner._retro_init()

    def test_h0_compares_original_ids_and_detects_drift(self):
        learner = self.learner
        learner.data_manager = SimpleNamespace(
            get_task_size=lambda j: 1,
            get_dataset=lambda classes, source, mode: ProbeDataset(),
        )
        backbone = ProbeBackbone()
        learner._network = SimpleNamespace(backbone=backbone)

        def local_loader(*args, **kwargs):
            kwargs["num_workers"] = 0
            return DataLoader(*args, **kwargs)

        with patch("utils.retro_learner.DataLoader", side_effect=local_loader):
            learner._cur_task = 0
            ids, feats = learner._rg_h0_ref(0)
            self.assertEqual(len(ids), 64)
            self.assertGreaterEqual(int(ids.min()), 1000)
            learner._rg_h0[0] = (ids, feats)
            learner._cur_task = 1
            with self.assertLogs(level="INFO") as captured:
                learner._rg_h0_check(1)
            self.assertIn("max_rel_drift=0.000e+00", captured.output[0])
            backbone.shift = 1.0
            with self.assertLogs(level="INFO") as captured:
                learner._rg_h0_check(1)
            drift = re.search(r"max_rel_drift=(\S+)", captured.output[0]).group(1)
            self.assertGreater(float(drift), 1e-5)
            learner._rg_h0[0] = (ids + 1, feats)
            with self.assertRaisesRegex(RuntimeError, "probe IDs differ"):
                learner._rg_h0_check(1)

    def test_m1_pair_reuses_one_mapping_for_both_variant_orders(self):
        learner = self.learner
        learner._network = SimpleNamespace(fc=SimpleNamespace(mapping_layer=[0, 1]))
        learner._rg_stats = {
            j: SimpleNamespace(n_cls=1, sample=lambda count, gen: (torch.zeros(2, 1), None))
            for j in range(2)
        }

        def train(fc, j, stats, ood, cfg, device, gen, real):
            metrics = dict(acc_before=0, acc_after=1, auc_before=0, auc_after=1, n_ood=len(ood))
            return torch.rand(1, generator=gen), metrics

        learned = []
        for variants in (("m1", "m1nc"), ("m1nc", "m1")):
            cache = {}
            with patch("utils.retro_learner.R.consolidate_head", side_effect=train) as run, \
                 patch("utils.retro_learner.R.head_logits", return_value=torch.zeros(2, 1)):
                result = {v: learner._rg_build_variant(v, 1, {0: torch.zeros(2, 1)}, cache)
                          for v in variants}
            self.assertEqual(run.call_count, 1)
            self.assertIs(result["m1"][0][0], result["m1nc"][0][0])
            self.assertIsNotNone(result["m1"][1])
            self.assertIsNone(result["m1nc"][1])
            learned.append(result["m1"][0][0])
        self.assertTrue(torch.equal(*learned))

    def test_bank_is_seeded_balanced_shared_and_optional(self):
        learner = self.learner
        learner.args["rg_bank_per_task"] = 7
        labels = torch.tensor([0] * 8 + [1] * 8 + [2] * 8)
        rows = torch.arange(len(labels), dtype=torch.float32).unsqueeze(1)
        feats = {0: rows, 1: rows + 50}
        with self.assertLogs(level="INFO") as captured:
            learner._rg_store_ood(2, feats, labels)
        self.assertIn("stored_per_head=7 bytes=28", captured.output[0])
        chosen = learner._rg_bank[0][2].flatten().long()
        self.assertTrue(torch.equal(chosen, learner._rg_bank[1][2].flatten().long() - 50))
        counts = labels[chosen].bincount()
        self.assertEqual(len(counts), 3)
        self.assertLessEqual(int(counts.max() - counts.min()), 1)
        learner._rg_bank.clear()
        learner._rg_store_ood(2, feats, labels)
        self.assertTrue(torch.equal(chosen, learner._rg_bank[0][2].flatten().long()))

        rare = torch.tensor([0] * 8 + [1] * 8 + [2])
        learner._rg_store_ood(2, {0: rows[:len(rare)]}, rare)
        chosen = learner._rg_bank[0][2].flatten().long()
        self.assertEqual(rare[chosen].bincount().tolist(), [3, 3, 1])
        learner._rg_bank.clear()
        learner.args["rg_ood_bank"] = False
        for task in range(1, 4):
            learner._rg_store_ood(task, feats, labels)
        self.assertEqual(learner._rg_bank, {})

    def test_retro_masks_unused_etf_classes_legacy_keeps_global_argmax(self):
        learner = self.learner
        learner.args["log_wp_tp"] = True
        learner._cur_task = 9
        learner.data_manager = SimpleNamespace(get_task_size=lambda j: 20 if j < 9 else 16, nb_tasks=10)
        head_logits = torch.zeros(10, 1, 20)
        head_logits[9, 0, 18] = 2.0
        head_logits[9, 0, 3] = 1.0
        targets = torch.tensor([183])
        learner.test_loader = [(torch.zeros(1), torch.ones(1, 1), targets)]

        class Network(nn.Module):
            backbone = ProbeBackbone()
            fc = None

            def forward(self, inputs, task):
                return {"logits": head_logits.reshape(1, -1)}

        learner._network = Network()
        with self.assertLogs(level="INFO") as legacy:
            Learner._log_wp_tp(learner)
        self.assertIn("TP=100.00 WP=100.00 ALL=0.00", legacy.output[0])
        self.assertIn("[RLEGACY] task=9 extra_global=1 old=0 new=1", legacy.output[1])

        with patch("utils.retro_learner.R.head_logits", side_effect=lambda fc, mapping, z: head_logits[mapping]):
            with self.assertLogs(level="INFO") as retro:
                learner._rg_evaluate(9, ["r0"], {"r0": {j: j for j in range(10)}}, {"r0": None})
        self.assertIn("[RINVALID] task=9 variant=r0 head=9 wins=1", retro.output[0])
        self.assertIn("TP=100.00 WP=100.00 ALL=100.00", retro.output[1])


class RetroPilotTests(unittest.TestCase):
    def setUp(self):
        self.learner = RetroMixin()
        self.learner.args = {"seed": 1993, "batch_size": 2, "retro": True}
        self.learner._device = "cpu"
        self.learner._retro_init()

    def test_real_calibration_is_captured_once_from_masked_own_task_train_scores(self):
        learner = self.learner
        learner.args["rg_variants"] = ["b1realgate"]
        learner._cur_task = learner._known_classes = 0
        learner._rg_cfg["bs"] = 2
        learner._network = nn.Module()
        learner._network.backbone = ProbeBackbone()
        learner._network.fc = SimpleNamespace(mapping_layer=["original"])
        learner.data_manager = SimpleNamespace(get_task_size=lambda j: 2, nb_tasks=1)
        feats = torch.tensor([[2., 1.], [1., 4.], [8., 2.]])
        labels = torch.tensor([0, 1, 0])

        def logits(fc, mapping, z):
            self.assertEqual(mapping, "original")
            self.assertLessEqual(len(z), 2)
            return torch.cat((z, torch.full((len(z), 1), 100.)), dim=1)

        extracted = [({0: feats}, labels), ({0: feats * 2}, labels)]
        with patch.object(learner, "_rg_loader") as loader, \
             patch.object(learner, "_rg_h0_ref"), patch.object(learner, "_rg_evaluate") as evaluate, \
             patch("utils.retro_learner.R.extract_path_feats", side_effect=extracted), \
             patch("utils.retro_learner.R.head_logits", side_effect=logits) as score:
            learner._retro_after_task()
            learner._retro_after_task()

        self.assertEqual([call.args[1] for call in loader.call_args_list], ["train", "train"])
        self.assertEqual(score.call_count, 2)
        mean, scale = learner._rg_real_score_stats[0]
        self.assertAlmostEqual(mean, 14 / 3)
        expected_scale = torch.tensor([2., 4., 8.], dtype=torch.float64).std(correction=0).item() + 1e-6
        self.assertAlmostEqual(scale, expected_scale)
        for call in evaluate.call_args_list:
            _, wanted, maps, calib = call.args
            self.assertEqual(wanted, ["r0", "b1realgate"])
            self.assertEqual(maps["b1real"], maps["r0"])
            self.assertEqual(calib["b1real"][0], (1 / scale, -mean / scale))

    def test_pilot_routes_share_source_scores_and_preserve_masked_r0_classes(self):
        learner = self.learner
        learner.data_manager = SimpleNamespace(get_task_size=lambda j: 2, nb_tasks=3)
        learner._network = SimpleNamespace(backbone=ProbeBackbone(), fc=None)
        targets = torch.tensor([0, 2, 4, 0, 4, 2])
        learner.test_loader = [(torch.arange(6), torch.arange(6).float().unsqueeze(1), targets)]
        r0 = torch.tensor([[3, 4, 2], [4, 3, 2], [4, 3, 2], [3, 2, 4], [1, 3, 4], [2, 4, 1]])
        m1 = torch.tensor([[4, 3, 5], [3, 4, 5], [3, 4, 5], [5, 3, 4], [3, 5, 4], [3, 5, 4]])

        def logits(fc, mapping, z):
            variant, head = mapping
            rows = z[:, 0].long()
            raw = (r0 if variant == "r0" else m1)[rows, head].float()
            first, second = (raw, raw - 1) if variant == "r0" else (raw - 1, raw)
            return torch.stack((first, second, torch.full_like(raw, 100)), dim=1)

        variants = ["r0", "b1", "m1", "b1real", "m1route", "b1gate", "b1realgate", "m1gate"]
        original = {j: ("r0", j) for j in range(3)}
        maps = dict(r0=original, b1=original, b1real=original, m1={j: ("m1", j) for j in range(3)})
        calib = dict(r0=None, m1=None, b1={0: (1, 3), 1: (1, 0), 2: (1, 0)},
                     b1real={0: (1, 0), 1: (1, 3), 2: (1, 0)})

        with patch("utils.retro_learner.R.head_logits", side_effect=logits) as score:
            with self.assertLogs(level="INFO") as captured:
                learner._rg_evaluate(2, variants, maps, calib)
            self.assertEqual(score.call_count, len(maps) * 3)

        confusion, metrics, aucs = {}, {}, {}
        for line in captured.output:
            if match := re.search(r"\[RTCM\] task=2 variant=(\S+) true=(\d+): (.+)", line):
                confusion.setdefault(match[1], []).append([int(x) for x in match[3].split()])
            if match := re.search(r"\[RETRO\] task=2 variant=(\S+) total: TP=(\S+) WP=(\S+) ALL=(\S+)", line):
                metrics[match[1]] = tuple(float(x) for x in match.groups()[1:])
            if match := re.search(r"\[RAUC\] task=2 variant=(\S+) (.+)", line):
                aucs[match[1]] = match[2]

        self.assertEqual(confusion["m1route"], confusion["m1"])
        self.assertEqual(metrics["m1route"], (metrics["m1"][0], 100., metrics["m1"][0]))
        self.assertEqual(metrics["m1"][1:], (0., 0.))
        for variant, source in (("m1route", "m1"), ("m1gate", "m1"), ("b1gate", "b1"),
                                ("b1realgate", "b1real")):
            self.assertEqual(aucs[variant], aucs[source])
        self.assertEqual(confusion["b1gate"], [[1, 0, 1], [2, 0, 0], [1, 0, 1]])
        self.assertEqual(confusion["b1realgate"], [[0, 1, 1], [0, 2, 0], [0, 1, 1]])
        self.assertEqual(confusion["m1gate"], [[1, 0, 1], [0, 2, 0], [0, 1, 1]])
        for variant in ("m1gate", "b1gate", "b1realgate"):
            self.assertEqual([row[2] for row in confusion[variant]], [row[2] for row in confusion["r0"]])
            self.assertEqual(metrics[variant], (metrics[variant][0], 100., metrics[variant][0]))

        learner.test_loader = [(torch.zeros(1), torch.zeros(1, 1), torch.zeros(1, dtype=torch.long))]
        with patch("utils.retro_learner.R.head_logits", side_effect=logits):
            with self.assertLogs(level="INFO") as captured:
                learner._rg_evaluate(0, ["r0", "m1gate"], maps, calib)
        self.assertTrue(any("variant=m1gate total: TP=100.00 WP=100.00 ALL=100.00" in line
                            for line in captured.output))


class RetroRound1Tests(unittest.TestCase):
    def test_all_arms_share_draws_preserve_state_and_exclude_the_newest_head(self):
        learner = RetroMixin()
        learner.args = dict(seed=1993, batch_size=8, retro=True, rg_round1=True,
                            rg_variants=["b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate"],
                            rg_provenance={}, dataset="cars", rg_epochs=1, rg_pseudo_per_class=4)
        learner._device = "cpu"
        learner._retro_init()
        learner._rg_cfg["bs"] = 4
        learner._network = nn.Module()
        learner._network.backbone = ProbeBackbone()
        learner._network.fc = Multi_lora_etf(2, 4, 8, 2)
        learner.data_manager = SimpleNamespace(
            get_task_size=lambda t: 2, nb_tasks=3, _class_order=list(range(6)),
            _train_targets=[i for i in range(6) for _ in range(16)],
            _test_targets=[i for i in range(6) for _ in range(16)],
        )

        def loader(classes, source, **kwargs):
            labels = torch.as_tensor(list(classes)).repeat_interleave(16)
            g = torch.Generator().manual_seed(int(labels[0]) + 123)
            feats = torch.randn(len(labels), 4, generator=g) + labels[:, None]
            batches = list(zip(torch.arange(len(labels)).split(8), feats.split(8), labels.split(8)))
            return batches

        with patch.object(learner, "_rg_loader", side_effect=loader):
            for task in range(3):
                learner._cur_task, learner._known_classes = task, 2 * task
                learner._network.fc.add_task_layer()
                learner._network.eval()
                before = learner._rg_state_digest(learner._network)
                rng = torch.get_rng_state()
                learner.test_loader = loader(range(2 * (task + 1)), "test")
                with self.assertLogs(level="INFO") as captured:
                    learner._retro_after_task()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(learner._rg_state_digest(learner._network), before)
                lines = "\n".join(captured.output)
                self.assertIn(f"[R1STATE] task={task} unchanged=1 newest_original=1", lines)
                self.assertEqual(len(re.findall(r"\[R1GATE\]", lines)), 5)
                self.assertEqual(len(re.findall(r"\[RETRO\]", lines)), 6)
                refits = [json.loads(row) for row in re.findall(r"\[R1REFIT\] (.+)", lines)]
                self.assertEqual(len(refits), task * 3)
                self.assertTrue(all(r["head"] < task for r in refits))
                for head in range(task):
                    records = {r["arm"]: r for r in refits if r["head"] == head}
                    self.assertEqual(set(records), {"m1", "m1synth", "m1id"})
                    for key in ("updates", "pseudo_sha256", "index_sha256", "pseudo_val_count"):
                        self.assertEqual(len({r[key] for r in records.values()}), 1)
                    self.assertEqual(records["m1"]["source_counts"], {
                        str(stage): 32 for stage in range(head + 1, task + 1)
                    })
                    self.assertEqual(records["m1"]["ood_train"], records["m1synth"]["ood_train"])
                    self.assertEqual(records["m1"]["ood_holdout"], records["m1synth"]["ood_holdout"])
                    self.assertEqual(records["m1id"]["ood_train"], 0)
                for head in range(task + 1):
                    digests = re.findall(rf"\[R1CAL\] task={task} head={head} .*sha256=(\w+)", lines)
                    self.assertEqual(len(digests), 4)
                    self.assertEqual(len(set(digests)), 1)


def _round_run(score_only, variants=None, tweak=None):
    """Run the three-task Round 1/2 fixture; returns (log text, learner)."""
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    learner = RetroMixin()
    arms = ["b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate"] + (["plattgate"] if score_only else [])
    learner.args = dict(seed=1993, batch_size=8, retro=True, rg_round1=True, rg_score_only=score_only,
                        rg_variants=variants or arms, rg_provenance={}, dataset="cars", rg_epochs=1,
                        rg_pseudo_per_class=4)
    learner._device = "cpu"
    learner._retro_init()
    learner._rg_cfg["bs"] = 4
    learner._network = nn.Module()
    learner._network.backbone = ProbeBackbone()
    learner._network.fc = Multi_lora_etf(2, 4, 8, 2)
    learner.data_manager = SimpleNamespace(
        get_task_size=lambda t: 2, nb_tasks=3, _class_order=list(range(6)),
        _train_targets=[i for i in range(6) for _ in range(16)],
        _test_targets=[i for i in range(6) for _ in range(16)])

    def loader(classes, source, **kwargs):
        labels = torch.as_tensor(list(classes)).repeat_interleave(16)
        g = torch.Generator().manual_seed(int(labels[0]) + 123)
        feats = torch.randn(len(labels), 4, generator=g) + labels[:, None]
        return list(zip(torch.arange(len(labels)).split(8), feats.split(8), labels.split(8)))

    out = []
    with patch.object(learner, "_rg_loader", side_effect=loader):
        for task in range(3):
            learner._cur_task, learner._known_classes = task, 2 * task
            learner._network.fc.add_task_layer()
            learner._network.eval()
            before = learner._rg_state_digest(learner._network)
            rng = torch.get_rng_state()
            learner.test_loader = loader(range(2 * (task + 1)), "test")
            with unittest.TestCase().assertLogs(level="INFO") as captured:
                learner._retro_after_task()
            assert torch.equal(rng, torch.get_rng_state())
            assert learner._rg_state_digest(learner._network) == before
            out.extend(captured.output)
    return "\n".join(out), learner


def _strip_time(line):
    return re.sub(r'"refit_seconds": [0-9.eE+-]+', '"refit_seconds": 0', line)


class RetroRound2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_log, _ = _round_run(False)
        cls.log, cls.learner = _round_run(True)

    def test_logged_records_satisfy_the_notebook_validator_contract(self):
        RetroLogTests.setUpClass()
        env = RetroLogTests.env
        platt = [json.loads(r) for r in re.findall(r"\[R2PLATT\] (.+)", self.log)]
        self.assertTrue(platt)
        for record in platt:
            self.assertEqual(set(record), set(env["R2PLATT_KEYS"]))
            self.assertGreaterEqual(record["grad_norm"], 0)
            self.assertGreater(record["n_holdout"], 0)
        # the real logger prefix (assertLogs adds "INFO:root:") must not defeat the line patterns
        prefixed = "\n".join("2026-12-18 10:00:00,000 [retro_learner.py] => " + line.split(":root:", 1)[-1]
                             for line in self.log.splitlines() if "[R2ROUTE]" in line or "[R2PAIR]" in line)
        self.assertEqual(len(env["R2ROUTE_RE"].findall(prefixed)), 2)
        self.assertEqual(len(env["R2PAIR_RE"].findall(prefixed)), 3)
        self.assertEqual(len(re.findall(r"\[R2ROUTE\]", prefixed)), 2)

    def test_flags_are_validated(self):
        with self.assertRaisesRegex(ValueError, "requires rg_round1"):
            learner = RetroMixin()
            learner.args = {"seed": 1, "retro": True, "rg_score_only": True}
            learner._retro_init()
        with self.assertRaises(ValueError):       # plattgate without rg_score_only
            _round_run(False, ["b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate", "plattgate"])
        with self.assertRaisesRegex(ValueError, "seven"):
            _round_run(True, ["b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate"])

    def test_platt_fits_use_m1_signature_and_no_extra_calibration_records(self):
        platt = [json.loads(r) for r in re.findall(r"\[R2PLATT\] (.+)", self.log)]
        self.assertEqual([(r["task"], r["head"]) for r in platt], [(1, 0), (2, 0), (2, 1)])
        refits = {(r["task"], r["head"]): r for r in
                  (json.loads(x) for x in re.findall(r"\[R1REFIT\] (.+)", self.log)) if r["arm"] == "m1"}
        for r in platt:
            m1 = refits[r["task"], r["head"]]
            for key in ("updates", "pseudo_sha256", "index_sha256"):
                self.assertEqual(r[key], m1[key])
            self.assertEqual(r["real_train_sha256_m1"], r["real_train_sha256_fit"])
            self.assertEqual(r["n_pos"], r["n_neg"])
            self.assertEqual(r["n_pos"], m1["updates"] * 4)
            self.assertLess(r["grad_norm"], 1e-10)
            self.assertGreater(r["alpha"], 0)
            self.assertAlmostEqual(r["a"], r["alpha"] * r["a_b1"])
            self.assertAlmostEqual(r["b"], r["alpha"] * r["b_b1"] + r["beta"])
            self.assertIn("auc_before", r)
            self.assertIn("ties_after_f32", r)
        # B1-gate coefficient is reused: R1CAL count per head is unchanged (b1, m1, m1id, m1synth)
        for task in range(3):
            for head in range(task + 1):
                self.assertEqual(len(re.findall(rf"\[R1CAL\] task={task} head={head} ", self.log)), 4)
        self.assertEqual(len(re.findall(r"\[R1GATE\]", self.log)), 6 * 3)
        self.assertEqual(len(re.findall(r"\[RETRO\]", self.log)), 7 * 3)
        self.assertEqual(len(re.findall(r"\[R2PAIR\]", self.log)), 3)
        self.assertEqual(len(re.findall(r"\[R2ROUTE\]", self.log)), 2)

    def test_disabled_flow_matches_enabled_flow_for_shared_arms(self):
        def shared(log):
            keep = []
            for line in log.splitlines():
                if re.search(r"\[(R1REFIT|R1CAL|RETRO|R1GATE|R1STATE|RTCM|R1MEM)\]", line) and "plattgate" not in line:
                    keep.append(_strip_time(line))
            return keep
        self.assertEqual(shared(self.base_log), shared(self.log))
        self.assertNotIn("R2PLATT", self.base_log)
        self.assertNotIn("score_only", self.base_log)
        self.assertIn("score_only", self.log)

    def test_stage0_and_stage1_match_r0(self):
        rows = {}
        for m in re.finditer(r"\[RETRO\] task=([01]) variant=(\S+) (total: .+)", self.log):
            rows.setdefault(m[1], {})[m[2]] = m[3]
        for task in ("0", "1"):
            self.assertEqual(rows[task]["plattgate"], rows[task]["r0"])


class RetroPlattRoutingTests(unittest.TestCase):
    """Fixture where pooled direct (a, b) coefficients must change routing; ties pick the first head."""

    def run_eval(self, platt_calib, r0_scores=None):
        learner = RetroMixin()
        learner.args = {"seed": 1993, "batch_size": 2, "retro": True}
        learner._device = "cpu"
        learner._retro_init()
        learner.data_manager = SimpleNamespace(get_task_size=lambda j: 2, nb_tasks=3)
        learner._network = SimpleNamespace(backbone=ProbeBackbone(), fc=None)
        targets = torch.tensor([0, 2, 4, 0])
        learner.test_loader = [(torch.arange(4), torch.arange(4).float().unsqueeze(1), targets)]
        raw = r0_scores if r0_scores is not None else torch.tensor([[3., 3., 1.], [4., 3., 2.], [4., 3., 2.], [1., 3., 4.]])

        def logits(fc, mapping, z):
            rows = z[:, 0].long()
            col = raw[rows, mapping]
            return torch.stack((col, col - 1, torch.full_like(col, 100)), dim=1)

        variants = ["r0", "b1gate", "m1gate", "plattgate"]
        maps = {k: {j: j for j in range(3)} for k in ("r0", "b1", "m1", "platt")}
        calib = dict(r0=None, m1=None, b1={j: (1.0, 0.0) for j in range(3)}, platt=platt_calib)
        with patch("utils.retro_learner.R.head_logits", side_effect=logits):
            with self.assertLogs(level="INFO") as captured:
                learner._rg_evaluate(2, variants, maps, calib)
        rows = {}
        for line in captured.output:
            if m := re.search(r"\[RTCM\] task=2 variant=plattgate true=(\d+): (.+)", line):
                rows[int(m[1])] = [int(x) for x in m[2].split()]
        return rows, "\n".join(captured.output)

    def test_direct_affine_changes_routing_and_ties_take_first_head(self):
        flat = {0: (1.0, 0.0), 1: (1.0, 0.0), 2: (1.0, 0.0)}
        base, _ = self.run_eval(flat)
        # image 0: heads 0 and 1 tie at 3 -> first head (0); image 3 gates to the new head (2)
        self.assertEqual(base[0][0], 1)
        boosted = {0: (1.0, 0.0), 1: (1.0, 5.0), 2: (1.0, 0.0)}
        moved, log = self.run_eval(boosted)
        self.assertEqual(moved[0][1], 1)
        self.assertNotEqual(base[0], moved[0])
        self.assertEqual(sum(row[2] for row in moved.values()), sum(row[2] for row in base.values()))
        self.assertIn("[R2PAIR] task=2", log)
        self.assertRegex(log, r"\[R2ROUTE\] task=2 arm=plattgate old_gated=\d+ old_head_differs_from_b1gate=[1-9]")

    def test_newest_head_coefficients_do_not_change_predictions(self):
        a, _ = self.run_eval({0: (1.0, 0.0), 1: (1.0, 5.0), 2: (1.0, 0.0)})
        b, _ = self.run_eval({0: (1.0, 0.0), 1: (1.0, 5.0), 2: (50.0, -123.0)})
        self.assertEqual(a, b)


class RetroLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = Path(__file__).resolve().parents[2] / "ipynb" / "fork-of-god-official.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        source = next(c["source"] for c in cells if any(s.startswith("# CELL 11:") for s in c["source"]))
        wp_definition = next(line for line in source if line.startswith("WP_RE"))
        start = next(i for i, line in enumerate(source) if line.startswith("RT_RE"))
        end = next(i for i, line in enumerate(source) if line.startswith("_rt_hdr = "))
        cls.env = {"re": re}
        exec(wp_definition + "".join(source[start:end]), cls.env)

    def validate(self, lines):
        log = "\n".join(lines)
        return self.env["retro_log_errors"](log, self.env["RT_RE"].findall(log))[0]

    def records(self):
        variants = ("r0", "b1", "m1", "m1nc")
        lines = ["[RCFG] nb_tasks=2 variants=" + ",".join(variants), "[RH0] task=1 max_rel_drift=0"]
        for t in range(2):
            suffix = (f"total: TP=100.00 WP=100.00 ALL=100.00 n={50 * (t + 1)} | "
                      f"old: TP={100*t:.2f} WP={100*t:.2f} ALL={100*t:.2f} n={50 * t} | "
                      "new: TP=100.00 WP=100.00 ALL=100.00 n=50")
            lines.append(f"[WPTP] task={t} {suffix}")
            lines.extend(f"[RETRO] task={t} variant={v} {suffix}" for v in variants)
        return lines

    def test_rejects_truncated_duplicate_and_nonfinite_logs(self):
        lines = self.records()
        self.assertEqual(self.validate(lines), [])
        for broken in (lines[:-1], lines + lines[-1:], lines + lines[:1], lines[:1] + lines[2:],
                       lines[:1] + ["[RH0] task=1 max_rel_drift=nan"] + lines[2:],
                       lines + ["[RH0] task=1 max_rel_drift=0"]):
            self.assertTrue(self.validate(broken), broken)

    def test_legacy_extra_allowance_and_good_ablation_pairs(self):
        lines = self.records()
        lines[-5] = lines[-5].replace("ALL=100.00 n=100", "ALL=98.00 n=100").replace(
            "new: TP=100.00 WP=100.00 ALL=100.00", "new: TP=100.00 WP=100.00 ALL=96.00")
        self.assertTrue(self.validate(lines))
        self.assertTrue(self.validate(lines + ["[RINVALID] task=1 variant=r0 head=1 wins=2"]))
        lines.append("[RLEGACY] task=1 extra_global=2 old=0 new=2")
        self.assertEqual(self.validate(lines), [])
        lines[-2] = lines[-2].replace("WP=100.00", "WP=99.00", 1)
        self.assertTrue(any("WP(m1)" in error for error in self.validate(lines)))

    def test_rejects_extra_count_wrong_direction_and_bad_new_size(self):
        lines = self.records()
        lines[-4] = lines[-4].replace("ALL=100.00 n=100", "ALL=98.00 n=100").replace(
            "new: TP=100.00 WP=100.00 ALL=100.00", "new: TP=100.00 WP=100.00 ALL=96.00")
        lines.append("[RLEGACY] task=1 extra_global=2 old=0 new=2")
        self.assertTrue(any("lệch ALL" in error for error in self.validate(lines)))
        lines = self.records()
        lines[-1] = lines[-1].removesuffix("n=50") + "n=9999"
        self.assertTrue(any("cỡ mẫu" in error for error in self.validate(lines)))

    def test_two_examples_at_cifar_size_exceed_parity_tolerance(self):
        lines = ["[RCFG] nb_tasks=1 variants=r0"]
        suffix = ("total: TP=100.00 WP=100.00 ALL=100.00 n=10000 | "
                  "old: TP=0.00 WP=0.00 ALL=0.00 n=0 | "
                  "new: TP=100.00 WP=100.00 ALL=100.00 n=10000")
        lines.append(f"[WPTP] task=0 {suffix}")
        lines.append(f"[RETRO] task=0 variant=r0 {suffix.replace('ALL=100.00', 'ALL=99.98')}")
        self.assertTrue(any("lệch ALL" in error for error in self.validate(lines)))
        lines[-1] = lines[-1].replace("ALL=99.98", "ALL=99.99")
        self.assertEqual(self.validate(lines), [])

    def test_round1_requires_metadata_and_complete_arm_set(self):
        lines = self.records()
        incomplete = lines[:]
        incomplete[0] = "[RCFG] nb_tasks=10 variants=r0,b1gate,b1realgate,m1synthgate,m1gate"
        self.assertIn("six arms", self.validate(incomplete)[0])
        self.assertEqual(self.env["round1_log_errors"]("", None, {}),
                         ["ROUND1 requires exactly one metadata record"])

    def test_round1_directional_errors_exclude_new_head(self):
        self.assertEqual(self.env["round1_route_counts"]([[7, 2, 3], [4, 6, 5], [1, 8, 9]]),
                         (6, 8, 9, 4, 2))


if __name__ == "__main__":
    unittest.main()
