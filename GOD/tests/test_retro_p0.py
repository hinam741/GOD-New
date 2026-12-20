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


_OLD_ARMS = ["b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate"]
_SHARED_TAGS = r"\[(R1REFIT|R1CAL|RETRO|R1GATE|R1STATE|RTCM|R1MEM)\]"


class _FixtureDS(Dataset):
    def __init__(self, feats, labels):
        self.feats, self.labels = feats, labels.numpy()
        self.images = feats.numpy()

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return i, self.feats[i], int(self.labels[i])


_C1B_ARMS = ["owgate", "twgate", "twplusgate", "ow2gate"]
# Production-like refit settings: with 2 classes per task the pseudo-ID step floor must exceed ceil(900/bs) as it does on Cars/CIFAR-100.
_C1B_KW = dict(bs=256, tweak=dict(rg_epochs=1, rg_pseudo_per_class=2000))


def _stage_run(mode, n_tasks=3, per_class=16, variants=None, tweak=None, bs=64):
    """Round 1 (mode None), 4B (e1/e2/e1e2) or 4C ("c1b") fixture on CPU. Returns (log text, learner)."""
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    extra = {"e1": ["m1ncgate"], "e2": ["curgate", "pastgate"], "e1e2": ["m1ncgate", "curgate", "pastgate"],
             "c1b": _C1B_ARMS}
    learner = RetroMixin()
    learner.args = dict(seed=1993, batch_size=8, retro=True, rg_round1=True, dataset="cars", rg_provenance={},
                        rg_variants=variants or _OLD_ARMS + extra.get(mode, []), rg_epochs=1,
                        rg_pseudo_per_class=4, rg_stage4b=None if mode == "c1b" else mode,
                        rg_stage4c="c1b" if mode == "c1b" else None)
    if tweak:
        learner.args.update(tweak)
    learner._device = "cpu"
    learner._retro_init()
    learner._rg_cfg["bs"] = bs
    learner._network = nn.Module()
    learner._network.backbone = ProbeBackbone()
    learner._network.fc = Multi_lora_etf(2, 4, 8, 2)
    learner.data_manager = SimpleNamespace(
        get_task_size=lambda t: 2, nb_tasks=n_tasks, _class_order=list(range(2 * n_tasks)),
        _train_targets=[i for i in range(2 * n_tasks) for _ in range(per_class)],
        _test_targets=[i for i in range(2 * n_tasks) for _ in range(16)])

    def loader(classes, source, **kwargs):
        n = per_class if source == "train" else 16
        labels = torch.as_tensor(list(classes)).repeat_interleave(n)
        g = torch.Generator().manual_seed(int(labels[0]) * 7 + (1 if source == "train" else 2))
        feats = torch.randn(len(labels), 4, generator=g) + labels[:, None]
        return list(zip(torch.arange(len(labels)).split(8), feats.split(8), labels.split(8)))

    def dataset(classes, source, mode=None):
        batches = loader(classes, source)
        return _FixtureDS(torch.cat([f for _, f, _ in batches]), torch.cat([y for _, _, y in batches]))

    learner.data_manager.get_dataset = dataset
    learner.data_manager._test_targets = np.asarray(learner.data_manager._test_targets)
    learner.data_manager._test_data = dataset(range(2 * n_tasks), "test").images
    learner.data_manager.use_path = False
    no_workers = lambda ds, **kw: DataLoader(ds, **{**kw, "num_workers": 0})
    out = []
    with patch.object(learner, "_rg_loader", side_effect=loader), \
         patch("utils.retro_learner.DataLoader", side_effect=no_workers):
        for task in range(n_tasks):
            learner._cur_task, learner._known_classes = task, 2 * task
            learner._network.fc.add_task_layer()
            learner._network.eval()
            before = learner._rg_state_digest(learner._network)
            rng = torch.get_rng_state()
            py_rng, np_rng = random.getstate(), np.random.get_state()
            learner.test_loader = DataLoader(dataset(range(2 * (task + 1)), "test"), batch_size=8)
            with unittest.TestCase().assertLogs(level="INFO") as captured:
                learner._retro_after_task()
            assert torch.equal(rng, torch.get_rng_state()), "global RNG changed"
            assert py_rng == random.getstate()
            np.testing.assert_equal(np_rng, np.random.get_state())
            assert learner._rg_state_digest(learner._network) == before, "network state changed"
            out.extend(captured.output)
    learner._fixture_loader = loader
    return "\n".join(out), learner


def _records(log, tag):
    return [json.loads(row) for row in re.findall(rf"\[{tag}\] (\{{.+\}})", log)]


def _shared_lines(log, arms):
    return [_strip_time(line.split(":root:", 1)[-1]) for line in log.splitlines()
            if re.search(_SHARED_TAGS, line) and not any(f" {arm} " in line or f"arm={arm}" in line or f"variant={arm}" in line
                                                         for arm in arms)]


class RetroStage4BFlagTests(unittest.TestCase):
    def init(self, **kwargs):
        learner = RetroMixin()
        learner.args = dict(seed=1, retro=True, rg_round1=True, **kwargs)
        learner._retro_init()
        return learner

    def test_flags_are_validated_and_default_is_off(self):
        self.assertIsNone(self.init()._rg_stage4b)
        self.assertIsNone(self.init(rg_stage4b=False)._rg_stage4b)
        for mode in ("e1", "e2", "e1e2"):
            self.assertEqual(self.init(rg_stage4b=mode)._rg_stage4b, mode)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            self.init(rg_stage4b="e3")
        with self.assertRaisesRegex(ValueError, "requires retro and rg_round1"):
            learner = RetroMixin()
            learner.args = dict(seed=1, retro=True, rg_stage4b="e1")
            learner._retro_init()
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self.init(rg_stage4b="e1", rg_score_only=True)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            self.init(rg_stage4b="e1", rg_round3=True, dataset="cub")
        for bad in (dict(rg_ood_bank=False), dict(rg_bank_per_task=400), dict(rg_val_frac=0.2)):
            with self.assertRaisesRegex(ValueError, "E2 requires"):
                self.init(rg_stage4b="e2", **bad)
        self.init(rg_stage4b="e1", rg_ood_bank=False)      # E1 has no bank requirement

    def test_old_variant_sets_are_not_widened_and_arm_sets_match_exactly(self):
        import utils.retro_learner as module
        self.assertEqual(module._ROUND1_VARIANTS, {"r0", *_OLD_ARMS})
        self.assertEqual(module._ROUND2_VARIANTS, module._ROUND1_VARIANTS | {"plattgate"})
        base = list(_OLD_ARMS)
        bad = {
            "e1 missing m1ncgate": ("e1", base),
            "e1 with e2 arms": ("e1", base + ["m1ncgate", "curgate"]),
            "e2 missing pastgate": ("e2", base + ["curgate"]),
            "e1e2 missing curgate": ("e1e2", base + ["m1ncgate", "pastgate"]),
            "e1e2 duplicate": ("e1e2", base + ["m1ncgate", "curgate", "pastgate", "pastgate"]),
            "off but new arm": (None, base + ["m1ncgate"]),
            "internal cur": (None, base + ["cur"]),
            "e2 missing old arm": ("e2", ["b1gate", "b1realgate", "m1idgate", "m1gate", "curgate", "pastgate"]),
        }
        for label, (mode, variants) in bad.items():
            with self.subTest(label), self.assertRaises(ValueError):
                _stage_run(mode, n_tasks=1, variants=variants)


class RetroStage4BOffTests(unittest.TestCase):
    def test_new_and_internal_names_are_rejected_before_any_data_work_even_without_round1(self):
        for name in ("m1ncgate", "curgate", "pastgate", "cur", "past"):
            for round1 in (False, True):
                learner = RetroMixin()
                learner.args = dict(seed=1, retro=True, rg_round1=round1, rg_variants=["b1", name])
                learner._device, learner._cur_task = "cpu", 0
                learner._retro_init()
                learner.data_manager = None      # any data access would raise AttributeError instead
                with self.subTest(name=name, round1=round1), self.assertRaisesRegex(ValueError, "require rg_stage4b"):
                    learner._retro_after_task()

    def test_legacy_m1nc_is_still_accepted(self):
        learner = RetroMixin()
        learner.args = dict(seed=1, retro=True, rg_variants=["b1", "m1", "m1nc"])
        learner._retro_init()
        learner.data_manager = SimpleNamespace(nb_tasks=1)
        learner._cur_task = 0
        learner._network = None
        with self.assertRaises(AttributeError):        # passes the name check and proceeds into data processing
            learner._retro_after_task()


class RetroStage4BE1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_log, _ = _stage_run(None)
        cls.log, cls.learner = _stage_run("e1")

    def test_m1ncgate_shares_the_m1_object_and_adds_no_refit_or_calibration(self):
        maps = _records(self.log, "R4MAP")
        self.assertEqual([(r["task"], r["head"]) for r in maps], [(1, 0), (2, 0), (2, 1)])
        for record in maps:
            self.assertEqual(set(record["arms"]), {"m1nc"})
            self.assertTrue(record["arms"]["m1nc"]["shared_with_m1"])
            self.assertEqual(record["arms"]["m1nc"]["sha256"], record["m1_sha256"])
        self.assertEqual(len(_records(self.log, "R1REFIT")), 3 * 3)
        self.assertEqual(len(re.findall(r"\[R4REFIT\]|\[R4POOL\]", self.log)), 0)
        self.assertNotRegex(self.log, r"\[R1CAL\][^\n]*arm=m1nc")
        self.assertEqual(len(re.findall(r"\[RETRO\]", self.log)), 7 * 3)
        self.assertEqual(len(re.findall(r"\[R1GATE\]", self.log)), 6 * 3)

    def test_six_round1_arms_are_unchanged_and_stage0_and_1_match_r0(self):
        self.assertEqual(_shared_lines(self.base_log, ["m1ncgate"]), _shared_lines(self.log, ["m1ncgate"]))
        rows = {}
        for m in re.finditer(r"\[RETRO\] task=([01]) variant=(\S+) (total: .+)", self.log):
            rows.setdefault(m[1], {})[m[2]] = m[3]
        for task in "01":
            self.assertEqual(rows[task]["m1ncgate"], rows[task]["r0"])

    def test_m1ncgate_is_a_gated_arm_on_the_uncalibrated_m1_mapping_with_r0_wp(self):
        import utils.retro_learner as module
        self.assertEqual(module._ROUTING_SOURCE["m1ncgate"], "m1nc")      # raw max-logit source, no z-score
        self.assertIn("m1ncgate", module._GATED_VARIANTS)
        for task in range(3):
            wp = {m[1]: re.search(r"WP=(\S+)", m[2]).group(1)
                  for m in re.finditer(rf"\[RETRO\] task={task} variant=(\S+) (total: [^|]+)", self.log)}
            self.assertEqual(wp["m1ncgate"], wp["r0"])


class RetroStage4BE2UnitTests(unittest.TestCase):
    def learner(self, t=3, j=0, bank=None, cur=500):
        learner = RetroMixin()
        learner.args = dict(seed=7, retro=True, rg_round1=True, rg_stage4b="e2", rg_epochs=1)
        learner._device = "cpu"
        learner._retro_init()
        learner._network = SimpleNamespace(fc=SimpleNamespace(mapping_layer=[object()] * (t + 1)))
        learner.data_manager = SimpleNamespace(get_task_size=lambda u: 2)
        learner._rg_stats = {j: SimpleNamespace(n_cls=2)}
        bank = {u: 500 for u in range(j + 1, t)} if bank is None else bank
        learner._rg_bank = {j: {u: torch.full((n, 4), float(u), dtype=torch.float16) for u, n in bank.items()}}
        learner._rg_bank[j][t] = torch.full((cur, 4), float(t), dtype=torch.float16)
        learner._rg_bank_ids = {u: (u << 40) + torch.arange(n) for u, n in {**bank, t: cur}.items()}
        learner._rg_bank_labels = {u: torch.arange(n) % 2 + 2 * u for u, n in {**bank, t: cur}.items()}
        return learner

    def run_refits(self, learner, j, t):
        calls = []

        def fake(fc, head, stats, ood, cfg, device, gen, ood_is_real=True, *, schedule=None, diagnostic_ood=None):
            calls.append(dict(train=ood, holdout=diagnostic_ood, schedule=schedule))
            info = dict(updates=3, pseudo_sha256="a" * 64, index_sha256="b" * 64)
            return object(), info

        consolidated = {("m1", j): (object(), {})}
        with patch("utils.retro_learner.R.consolidate_head", side_effect=fake), \
             self.assertLogs(level="INFO") as captured:
            learner._rg_e2_refits(j, t, consolidated)
        return calls, consolidated, "\n".join(captured.output)

    def test_quota_rounds_down_and_gives_the_remainder_to_the_nearest_tasks(self):
        quota = RetroMixin._rg_past_quota
        self.assertEqual(quota([5], 500), {5: 500})
        self.assertEqual(quota([1, 2, 3], 500), {1: 166, 2: 167, 3: 167})
        self.assertEqual(quota([1, 2, 3, 4, 5, 6, 7], 500), {1: 71, 2: 71, 3: 71, 4: 71, 5: 72, 6: 72, 7: 72})
        self.assertEqual(sum(quota(list(range(1, 9)), 500).values()), 500)

    def test_two_arms_get_500_samples_split_450_50_with_one_schedule_and_fp32(self):
        learner = self.learner(t=4, j=0)
        calls, consolidated, log = self.run_refits(learner, 0, 4)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0]["schedule"], calls[1]["schedule"])
        for call in calls:
            self.assertEqual((len(call["train"]), len(call["holdout"])), (450, 50))
            self.assertEqual(call["train"].dtype, torch.float32)
            self.assertEqual(call["holdout"].dtype, torch.float32)
        cur_values = {float(v) for v in calls[0]["train"][:, 0]} | {float(v) for v in calls[0]["holdout"][:, 0]}
        past_values = {float(v) for v in calls[1]["train"][:, 0]} | {float(v) for v in calls[1]["holdout"][:, 0]}
        self.assertEqual(cur_values, {4.0})
        self.assertEqual(past_values, {1.0, 2.0, 3.0})
        pool = _records(log, "R4POOL")[0]
        self.assertEqual((pool["compared"], pool["reason"], pool["sources_present"], pool["sources_expected"]),
                         (True, None, 3, 3))
        refits = {r["arm"]: r for r in _records(log, "R4REFIT")}
        self.assertEqual(set(refits), {"cur", "past"})
        self.assertEqual(refits["cur"]["source_lags_pre"], {"0": 500})
        self.assertEqual(refits["past"]["source_lags_pre"], {"1": 167, "2": 167, "3": 166})
        for record in refits.values():
            self.assertEqual((record["budget"], record["train"], record["holdout"], record["id_overlap"]),
                             (500, 450, 50, 0))
            self.assertEqual(record["dtype"], "float16->float32")
            self.assertEqual(record["head_age"], 4)
        self.assertNotEqual(consolidated["cur", 0][0], consolidated["m1", 0][0])
        self.assertNotEqual(consolidated["past", 0][0], consolidated["m1", 0][0])
        self.assertEqual(refits["cur"]["pseudo_sha256"], refits["past"]["pseudo_sha256"])

    def test_empty_or_short_source_makes_both_arms_reuse_the_m1_object(self):
        cases = {
            "empty bank (head t-1)": (self.learner(t=2, j=1, bank={}), 1, 2, "empty"),
            "current has 499": (self.learner(t=2, j=0, bank={1: 500}, cur=499), 0, 2, "short"),
        }
        for label, (learner, j, t, reason) in cases.items():
            with self.subTest(label):
                calls, consolidated, log = self.run_refits(learner, j, t)
                self.assertEqual(calls, [])
                self.assertIs(consolidated["cur", j], consolidated["m1", j])
                self.assertIs(consolidated["past", j], consolidated["m1", j])
                pool = _records(log, "R4POOL")[0]
                self.assertEqual((pool["compared"], pool["reason"]), (False, reason))
                self.assertEqual(learner._rg_e2_pairs[t, j], dict(compared=False, reason=reason))
                self.assertEqual(_records(log, "R4REFIT"), [])

    def test_single_past_source_of_499_is_short_and_exact_500_refits(self):
        learner = self.learner(t=2, j=0, bank={1: 499})
        calls, consolidated, _ = self.run_refits(learner, 0, 2)
        self.assertEqual(calls, [])
        self.assertIs(consolidated["cur", 0], consolidated["m1", 0])
        learner = self.learner(t=2, j=0, bank={1: 500})
        calls, _, _ = self.run_refits(learner, 0, 2)
        self.assertEqual(len(calls), 2)

    def test_quota_violation_and_duplicate_keys_raise(self):
        learner = self.learner(t=4, j=0, bank={1: 100, 2: 500, 3: 500})      # total 1100, quota for task 1 is 166
        with self.assertRaisesRegex(RuntimeError, "too small for its quota"):
            self.run_refits(learner, 0, 4)
        learner = self.learner(t=2, j=0, bank={1: 500})
        learner._rg_bank_ids[1][7] = learner._rg_bank_ids[1][3]
        with self.assertRaisesRegex(RuntimeError, "500 distinct samples"):
            self.run_refits(learner, 0, 2)
        learner = self.learner(t=3, j=0, bank={1: 500, 2: 500})
        del learner._rg_bank_ids[1]
        with self.assertRaisesRegex(RuntimeError, "missing source tasks"):
            self.run_refits(learner, 0, 3)


class RetroStage4BE2RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_log, _ = _stage_run(None, n_tasks=4, per_class=300)
        cls.log, cls.learner = _stage_run("e2", n_tasks=4, per_class=300)
        cls.both_log, cls.both = _stage_run("e1e2", n_tasks=4, per_class=300)
        cls.small_log, _ = _stage_run("e2")

    def test_one_pool_line_per_pair_and_two_refits_per_compared_pair(self):
        pools = _records(self.log, "R4POOL")
        self.assertEqual([(r["task"], r["head"]) for r in pools], [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
        compared = {(r["task"], r["head"]): r["compared"] for r in pools}
        self.assertEqual(compared, {(1, 0): False, (2, 0): True, (2, 1): False, (3, 0): True, (3, 1): True,
                                    (3, 2): False})
        self.assertEqual({(r["task"], r["head"]): r["reason"] for r in pools if not r["compared"]},
                         {(1, 0): "empty", (2, 1): "empty", (3, 2): "empty"})
        refits = _records(self.log, "R4REFIT")
        self.assertEqual(len(refits), 2 * 3)
        by_pair = {}
        for r in refits:
            by_pair.setdefault((r["task"], r["head"]), {})[r["arm"]] = r
            self.assertEqual((r["budget"], r["train"], r["holdout"], r["id_overlap"]), (500, 450, 50, 0))
        for (t, j), arms in by_pair.items():
            self.assertEqual(set(arms), {"cur", "past"})
            self.assertEqual(arms["cur"]["updates"], arms["past"]["updates"])
            self.assertEqual(arms["cur"]["pseudo_sha256"], arms["past"]["pseudo_sha256"])
            self.assertEqual(arms["cur"]["index_sha256"], arms["past"]["index_sha256"])
            self.assertEqual(arms["cur"]["source_lags_pre"], {"0": 500})
            self.assertEqual(sum(arms["past"]["source_lags_pre"].values()), 500)
            self.assertEqual(set(arms["past"]["source_lags_pre"]), {str(t - u) for u in range(j + 1, t)})
            self.assertNotEqual(arms["cur"]["train_ids_sha256"], arms["past"]["train_ids_sha256"])

    def test_mapping_sharing_follows_the_design(self):
        for record in _records(self.log, "R4MAP"):
            pair = (record["task"], record["head"])
            shared = pair in {(1, 0), (2, 1), (3, 2)}
            self.assertEqual(set(record["arms"]), {"cur", "past"})
            for arm in record["arms"].values():
                self.assertEqual((arm["shared_with_m1"], arm["shared_required"]), (shared, shared))
                self.assertEqual(arm["sha256"] == record["m1_sha256"], shared)

    def test_old_arms_match_round1_and_runs_have_matching_denominators(self):
        arms = ["curgate", "pastgate", "cur", "past"]
        self.assertEqual(_shared_lines(self.base_log, arms), _shared_lines(self.log, arms))
        self.assertEqual(_shared_lines(self.base_log, ["m1ncgate", *arms]), _shared_lines(self.both_log, ["m1ncgate", *arms]))
        tasks = _records_task(self.log)
        for (stage, true), rows in tasks.items():
            self.assertEqual(len({n for _, n in rows.values()}), 1, (stage, true))
        self.assertEqual(len(re.findall(r"\[RETRO\]", self.log)), 8 * 4)
        self.assertEqual(len(re.findall(r"\[RETRO\]", self.both_log)), 9 * 4)
        self.assertEqual(len(re.findall(r"\[RFORGET\]", self.both_log)), 9)
        prov = [(int(a), int(b), int(c)) for a, b, c in re.findall(
            r"\[R4PROV\] task=(\d+) id_bytes=(\d+) label_bytes=(\d+)", self.both_log)]
        self.assertEqual(prov, [(t, 8 * 500 * t, 8 * 500 * t) for t in range(4)])
        self.assertNotIn("R4PROV", self.base_log)
        self.assertEqual(len(re.findall(r"\[R4PROV\]", self.small_log)), 3)     # E2 on a small bank still reports it
        self.assertEqual(len(re.findall(r"\[RTCM\] task=3", self.both_log)), 9 * 4)
        self.assertEqual(len(re.findall(r"\[RTCM\] task=[0-2]", self.both_log)), 0)

    def test_stage0_and_stage1_equal_r0_and_provenance_is_report_only(self):
        rows = {}
        for m in re.finditer(r"\[RETRO\] task=([01]) variant=(\S+) (total: .+)", self.both_log):
            rows.setdefault(m[1], {})[m[2]] = m[3]
        for task in "01":
            for arm in ("m1ncgate", "curgate", "pastgate"):
                self.assertEqual(rows[task][arm], rows[task]["r0"])
        bank_bytes = re.findall(r"\[R1MEM\] task=3 bank_bytes=(\d+)", self.both_log)
        self.assertEqual(bank_bytes, re.findall(r"\[R1MEM\] task=3 bank_bytes=(\d+)", self.base_log))

    def test_small_bank_run_falls_back_everywhere_with_reason_short(self):
        pools = _records(self.small_log, "R4POOL")
        self.assertEqual(len(pools), 3)
        self.assertFalse(any(r["compared"] for r in pools))
        self.assertEqual({r["reason"] for r in pools}, {"empty", "short"})
        self.assertEqual(_records(self.small_log, "R4REFIT"), [])

    def test_stored_sample_keys_reproduce_every_bank_row(self):
        learner = self.both
        loader = learner._fixture_loader
        for u in range(1, 4):
            self.assertEqual(len(learner._rg_bank_ids[u]), 500)
            keys = learner._rg_bank_ids[u]
            self.assertTrue(torch.equal(keys >> 40, torch.full_like(keys, u)))
            rows = (keys & ((1 << 40) - 1)).long()
            self.assertEqual(len(rows.unique()), 500)
            for head in learner._rg_bank:
                if u not in learner._rg_bank[head]:
                    continue
                expected = torch.cat([f for _, f, _ in loader([2 * u, 2 * u + 1], "train")])[rows].half()
                self.assertTrue(torch.equal(expected, learner._rg_bank[head][u]))
            labels = torch.cat([y for _, _, y in loader([2 * u, 2 * u + 1], "train")])[rows]
            self.assertTrue(torch.equal(labels, learner._rg_bank_labels[u]))

    def test_recording_keys_does_not_change_bank_or_rng(self):
        feats = {0: torch.arange(40, dtype=torch.float32).reshape(20, 2)}
        labels = torch.arange(20) % 4
        ids = torch.arange(100, 120)
        results = []
        for stage in ("e2", None):
            learner = RetroMixin()
            learner.args = dict(seed=3, retro=True, rg_round1=bool(stage), rg_stage4b=stage)
            learner._retro_init()
            learner.args["rg_bank_per_task"] = 6
            rng = torch.get_rng_state()
            learner._rg_store_ood(2, feats, labels, ids=ids)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            results.append(learner)
        self.assertTrue(torch.equal(results[0]._rg_bank[0][2], results[1]._rg_bank[0][2]))
        self.assertEqual(results[1]._rg_bank_ids, {})
        keys = results[0]._rg_bank_ids[2]
        self.assertTrue(torch.equal(keys & ((1 << 40) - 1), ids[(results[0]._rg_bank[0][2][:, 0].long() // 2)]))

    def test_arm_with_a_replaced_original_head_is_rejected(self):
        learner = RetroMixin()
        learner.args = dict(seed=1, retro=True, rg_round1=True, rg_stage4b="e2")
        learner._retro_init()
        original, shared = nn.Linear(2, 2), nn.Linear(2, 2)
        learner._network = SimpleNamespace(fc=SimpleNamespace(mapping_layer=[original, nn.Linear(2, 2)]))
        learner._rg_e2_pairs = {(1, 0): dict(compared=True, reason=None)}
        consolidated = {("m1", 0): (shared, {})}
        maps = {"m1": {0: shared}, "cur": {0: shared}, "past": {0: nn.Linear(2, 2)}}   # compared pair but cur reuses M1
        with self.assertRaisesRegex(RuntimeError, "sharing violates"):
            learner._rg_log_r4map(1, maps, consolidated)
        maps["cur"] = {0: original}
        with self.assertRaisesRegex(RuntimeError, "original head"):
            learner._rg_log_r4map(1, maps, consolidated)
        maps["cur"] = {0: nn.Linear(2, 2)}
        maps["cur"][0].load_state_dict(original.state_dict())
        with self.assertRaisesRegex(RuntimeError, "original head"):
            learner._rg_log_r4map(1, maps, consolidated)


def _records_task(log):
    rows = {}
    for stage, arm, true, correct, routed, n in re.findall(
            r"\[RTASK\] stage=(\d+) arm=(\w+) true=(\d+) correct=(\d+) routed=(\d+) n=(\d+)", log):
        rows.setdefault((int(stage), int(true)), {})[arm] = (int(correct), int(n))
    return rows


NOTEBOOK = Path(__file__).resolve().parents[2] / "ipynb" / "fork-of-god-official.ipynb"


def _archived_4c_cell10(source):
    """CELL 10 as it was while 4C was the active launcher: the commented 4C archive, uncommented again.

    The notebook now ends with the CUB Round 3 export launcher; the tests below keep checking the 4C launcher
    semantics on this reconstruction. Exact archive retention is asserted in test_export_cub_round3.py."""
    note = "# (Lưu trữ 19/12/2026 khi chuyển sang export CUB Round 3 seed 1996"
    if note not in source:
        return source
    head, rest = source.split(note, 1)
    archived = rest.split("\n", 1)[1].split("\n\n# ===== ROUND3 EXPORT", 1)[0]
    return head + "\n".join("" if line == "#" else line[2:] for line in archived.splitlines()) + "\n"


def _notebook_cell(label):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    cell = next("".join(c["source"]) for c in cells if any(s.startswith(f"# CELL {label}") for s in c["source"][:3]))
    return _archived_4c_cell10(cell) if label == "10" else cell


@unittest.skipUnless(NOTEBOOK.is_file(), "the ignored notebook is not present")
class RetroStage4CLauncherTests(unittest.TestCase):
    """CELL 5 config generation and CELL 10 launcher, with subprocess mocked (no Kaggle, no GPU)."""

    OLD = ["b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate"]
    NEW = ["owgate", "twgate", "twplusgate", "ow2gate"]
    REAL_SHA = "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"

    @classmethod
    def setUpClass(cls):
        import hashlib
        import tempfile
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.base = root / "GOD"
        cls.data = root / "data"
        (cls.base / "utils").mkdir(parents=True)
        (cls.base / "REVISION").write_text("0" * 40 + "\n")
        for name in ("retro_learner.py", "retro.py"):
            (cls.base / "utils" / name).write_text((Path(__file__).resolve().parents[1] / "utils" / name)
                                                   .read_text(encoding="utf-8"), encoding="utf-8")
        for split in ("train", "test"):
            (cls.data / "cars" / split / "c0").mkdir(parents=True)
            (cls.data / "cars" / split / "c0" / "a.jpg").write_bytes(b"x" + split.encode())
        (cls.data / "cifar-100-python").mkdir(parents=True)
        for name in ("train", "test", "meta"):
            (cls.data / "cifar-100-python" / name).write_bytes(name.encode())
        cls.checkpoint = root / "weights.pth"
        cls.checkpoint.write_bytes(b"fake checkpoint")
        cls.fake_sha = hashlib.sha256(b"fake checkpoint").hexdigest()
        backup = NOTEBOOK.parents[1] / "backups/ipynb" / (NOTEBOOK.name + ".bak_20261219_r3export")
        if not backup.is_file():
            raise unittest.SkipTest("archived active 4C notebook is not present")
        cls.cell5 = _notebook_cell("5")
        cls.cell10 = "".join(json.loads(backup.read_bytes())["cells"][9]["source"])
        cls.cell5_globals = {"BASE_EXEC_DIR": str(cls.base)}
        with patch("builtins.print"):
            exec(cls.cell5, cls.cell5_globals)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def namespace(self, **extra):
        ns = dict(self.cell5_globals)
        ns.update(BASE_EXEC_DIR=str(self.base), TIER="paper", VIT_VARIANT="in1k", w=str(self.checkpoint),
                  DATA_DIR=str(self.data), CODE_INPUT="mock-input")
        ns.update(extra)
        return ns

    def launch(self, ns, source=None):
        source = source or self.cell10.replace(self.REAL_SHA, self.fake_sha)
        with patch("subprocess.run") as run, patch("shutil.which", return_value=None), \
                patch("builtins.print") as printed:
            exec(source, ns)
        return run, printed

    def test_cell5_generates_the_two_4c_configs_and_still_the_six_4b_configs(self):
        exps = self.base / "exps"
        self.assertEqual(sorted(p.name for p in exps.glob("*rg_4c_*")),
                         [f"{ds}_paper_rg_4c_c1b_T10.json" for ds in ("cars", "cifar100")])
        self.assertEqual(len(list(exps.glob("*rg_4b_*"))), 6)
        for ds in ("cars", "cifar100"):
            round1 = json.loads((exps / f"{ds}_paper_rg_round1_T10.json").read_text())
            cfg = json.loads((exps / f"{ds}_paper_rg_4c_c1b_T10.json").read_text())
            self.assertEqual((cfg["rg_stage4c"], cfg["rg_variants"], cfg["seed"], cfg["prefix"], cfg["logname"]),
                             ("c1b", self.OLD + self.NEW, [1993], "rg_4c_c1b", f"{ds}_paper_rg_4c_c1b_T10"))
            self.assertTrue(cfg["rg_round1"])
            self.assertFalse(cfg.get("rg_score_only") or cfg.get("rg_round3") or cfg.get("rg_stage4b"))
            same = {k: v for k, v in cfg.items() if k not in ("rg_stage4c", "rg_variants", "prefix", "logname", "rg_provenance")}
            self.assertEqual(same, {k: v for k, v in round1.items() if k not in ("rg_variants", "prefix", "logname")})
            self.assertNotIn("rg_stage4c", round1)
        self.assertFalse(list(exps.glob("*rg_4c_*_T10_s*")))

    def test_launcher_has_one_active_block_and_everything_earlier_is_archived(self):
        import ast
        source = self.cell10
        ast.parse(source)
        top = ast.parse(source).body
        names = {t.id for n in top if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        names |= {n.name for n in top if isinstance(n, ast.FunctionDef)}
        self.assertEqual(names, {"DS", "STAGE", "STAGE4C_SEED", "STAGE4C_CHECKPOINT_SHA256", "STAGE4C_OLD_ARMS",
                                 "STAGE4C_NEW_ARMS", "prepare_4c"})
        for marker in ("ROUND3", "ROUND2", "ROUND1", "prepare_round", "round3_official_cub", 'STAGE == "P0"',
                       'STAGE == "PILOT"', "prepare_4b", 'STAGE == "4B"', "STAGE4B_MODE"):
            for number, line in enumerate(source.splitlines(), 1):
                if marker in line:
                    self.assertTrue(line.lstrip().startswith("#"), f"active prior-round line {number}: {line}")
        for text in ("def round3_official_cub", "def prepare_round3", "def prepare_4b"):
            self.assertIn("# " + text, source)

    def test_archived_4b_and_round3_text_are_retained_exactly(self):
        backup = NOTEBOOK.parents[1] / "backups/ipynb" / (NOTEBOOK.name + ".bak_20261219_4c")
        if not backup.is_file():
            self.skipTest("pre-4C notebook backup is not present")
        original = "".join(json.loads(backup.read_text(encoding="utf-8"))["cells"][9]["source"])
        note = "# (Lưu trữ 19/12/2026 khi chuyển sang 4C"
        archived, active = self.cell10.split(note, 1)[1].split("\n", 1)[1].split("\n# ===== 4C |", 1)
        recovered = "\n".join("" if line == "#" else line[2:] for line in archived.splitlines())
        self.assertEqual(recovered.strip(), ("# ===== 4B |" + original.split("# ===== 4B |", 1)[1]).strip())
        self.assertEqual(self.cell10.split(note, 1)[0].strip(), original.split("# ===== 4B |", 1)[0].strip()
                         .replace("4B: rg_4b_<mode> (xem khối 4B cuối cell)",
                                  "4B (lưu trữ): rg_4b_<mode> | 4C: rg_4c_c1b (khối 4C cuối cell)"))

    def test_both_datasets_launch_exactly_one_matching_job_even_with_stale_state(self):
        stale = [{}, {"STAGE": "ROUND3", "DS": "cub"}, {"STAGE": "ROUND1", "DS": "imageneta"},
                 {"STAGE": "P0", "DS": "cars"}, {"STAGE": "PILOT"}, {"STAGE": "4B", "DS": "cifar100", "STAGE4B_MODE": "e2"}]
        for ds in ("cars", "cifar100"):
            for state in stale:
                with self.subTest(ds=ds, stale=state):
                    source = self.cell10.replace('DS = "cars"', f'DS = "{ds}"').replace(self.REAL_SHA, self.fake_sha)
                    ns = self.namespace(**state)
                    run, _ = self.launch(ns, source)
                    self.assertEqual(run.call_count, 1)
                    args, kwargs = run.call_args
                    config = self.base / "exps" / f"{ds}_paper_rg_4c_c1b_T10.json"
                    self.assertEqual(args[0][1:], ["main.py", "--config", str(config)])
                    self.assertEqual((kwargs["cwd"], kwargs["check"]), (str(self.base), True))
                    self.assertEqual(ns["STAGE"], "4C")
                    cfg = json.loads(config.read_text())
                    self.assertEqual((cfg["rg_stage4c"], cfg["rg_provenance"]["dataset"], cfg["rg_provenance"]["seed"],
                                      cfg["rg_provenance"]["tasks"], cfg["rg_provenance"]["mode"],
                                      cfg["rg_provenance"]["checkpoint_variant"]), ("c1b", ds, 1993, 10, "All", "in1k"))
                    self.assertEqual(cfg["rg_provenance"]["full_config"]["rg_variants"], cfg["rg_variants"])
                    self.assertNotIn("prepare_round3", ns)

    def test_default_launch_is_cars(self):
        ns = self.namespace()
        run, _ = self.launch(ns)
        self.assertEqual(ns["DS"], "cars")
        self.assertTrue(run.call_args[0][0][-1].endswith("cars_paper_rg_4c_c1b_T10.json"))

    def test_invalid_selection_wrong_checkpoint_stale_code_or_edited_config_never_launch(self):
        good = self.cell10.replace(self.REAL_SHA, self.fake_sha)
        cases = {
            "wrong dataset": good.replace('DS = "cars"', 'DS = "cub"'),
            "wrong seed": good.replace("STAGE4C_SEED = 1993", "STAGE4C_SEED = 1994"),
            "wrong checkpoint": self.cell10,
        }
        for label, source in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                self.launch(self.namespace(), source)
        config = self.base / "exps" / "cars_paper_rg_4c_c1b_T10.json"
        for label, change in (("dropped arm", lambda c: c.update(rg_variants=c["rg_variants"][:-1])),
                              ("4b flag", lambda c: c.update(rg_stage4b="e1")),
                              ("other mode", lambda c: c.update(rg_stage4c="c2"))):
            with self.subTest("tampered config: " + label):
                original = config.read_text()
                cfg = json.loads(original)
                change(cfg)
                config.write_text(json.dumps(cfg))
                try:
                    with self.assertRaises(ValueError):
                        self.launch(self.namespace(), good)
                finally:
                    config.write_text(original)
        with self.subTest("old god-code"):
            learner = self.base / "utils" / "retro_learner.py"
            original = learner.read_text(encoding="utf-8")
            learner.write_text(original.replace("_rg_c1b_refits", "_removed"), encoding="utf-8")
            try:
                with self.assertRaisesRegex(RuntimeError, "Update the god-code"):
                    self.launch(self.namespace(), good)
            finally:
                learner.write_text(original, encoding="utf-8")


@unittest.skipUnless(NOTEBOOK.is_file(), "the ignored notebook is not present")
class RetroStage4BValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import math
        import hashlib
        from collections import Counter
        from math import ceil, floor
        source = _notebook_cell("11").splitlines(keepends=True)
        wp_definition = next(line for line in source if line.startswith("WP_RE"))
        start = next(i for i, line in enumerate(source) if line.startswith("RT_RE"))
        end = next(i for i, line in enumerate(source) if line.startswith("_rt_hdr = "))
        cls.env = dict(re=re, json=json, math=math, hashlib=hashlib, Counter=Counter, ceil=ceil, floor=floor)
        exec(wp_definition + "".join(source[start:end]), cls.env)
        cls.logs = {}
        for mode in ("e1", "e2", "e1e2"):
            log, _ = _stage_run(mode, n_tasks=4, per_class=300, bs=256, tweak=dict(rg_epochs=5, rg_pseudo_per_class=200))
            cls.logs[mode] = "\n".join(line.split(":root:", 1)[-1] for line in log.splitlines())

    def parts(self, mode, log=None):
        log = log or self.logs[mode]
        env = self.env
        rows = env["RT_RE"].findall(log)
        by_task = {(row[1], int(row[0])): row for row in rows}
        return log, by_task, [2] * 4, [600] * 4, [32] * 4

    def errors(self, mode, log=None):
        log, by_task, class_sizes, train_sizes, test_sizes = self.parts(mode, log)
        return self.env["stage4b_log_errors"](log, mode, by_task, class_sizes, train_sizes, test_sizes)

    def test_arm_sets_are_exact_and_round1_sets_are_unchanged(self):
        env = self.env
        self.assertEqual(env["ROUND1_VARIANTS"], {"r0", *_OLD_ARMS})
        self.assertEqual(env["ROUND2_VARIANTS"], env["ROUND1_VARIANTS"] | {"plattgate"})
        for mode, extra in {"e1": {"m1ncgate"}, "e2": {"curgate", "pastgate"},
                            "e1e2": {"m1ncgate", "curgate", "pastgate"}}.items():
            self.assertEqual(env["stage4b_mode"](env["ROUND1_VARIANTS"] | extra), mode)
        for bad in (env["ROUND1_VARIANTS"], env["ROUND1_VARIANTS"] | {"curgate"}, env["ROUND1_VARIANTS"] | {"pastgate"},
                    env["ROUND1_VARIANTS"] | {"m1ncgate", "curgate"}, env["ROUND2_VARIANTS"] | {"m1ncgate"},
                    {"r0", "m1gate", "m1ncgate"}):
            self.assertIsNone(env["stage4b_mode"](bad))
        extra_arm_log = "[RCFG] nb_tasks=10 variants=r0,b1gate,b1realgate,m1idgate,m1synthgate,m1gate,curgate"
        self.assertIn("STAGE4B requires", env["retro_log_errors"](extra_arm_log, [])[0][0])

    def test_complete_fixture_logs_of_each_mode_validate_and_report(self):
        import io
        from contextlib import redirect_stdout
        for mode in ("e1", "e2", "e1e2"):
            with self.subTest(mode):
                self.assertEqual(self.errors(mode), [])
                log, by_task, *_ , test_sizes = self.parts(mode)
                names = sorted({arm for arm, _ in by_task}, key=lambda a: (a != "r0", a))
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    self.env["report_stage4b"](log, mode, names, by_task, test_sizes)
                text = buffer.getvalue()
                self.assertIn(f"4B {mode} | contrasts", text)
                self.assertIn("exploratory", text)
                if mode != "e2":
                    self.assertIn("interaction computed two ways agrees exactly (rational counts / integers): yes", text)
                    self.assertIn("m1gate - m1ncgate (main)", text)
                if mode != "e1":
                    self.assertIn("pastgate - curgate (main)", text)
                    self.assertIn("compared 2/3 old heads", text)

    def test_verdicts_wait_for_round1_parity_and_coverage_is_reported_per_stage_and_pair(self):
        import io
        from contextlib import redirect_stdout
        log, by_task, *_, test_sizes = self.parts("e1e2")
        names = sorted({arm for arm, _ in by_task}, key=lambda a: (a != "r0", a))
        text = {}
        for flag in (True, False):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.env["report_stage4b"](log, "e1e2", names, by_task, test_sizes, verdicts=flag)
            text[flag] = buffer.getvalue()
        verdict_markers = ("Chưa đủ tín hiệu", "có lợi cho đầu đã học lại", "làm giảm accuracy", "gói bank tốt hơn", "task hiện tại tốt hơn")
        self.assertTrue(any(m in text[True] for m in verdict_markers))
        self.assertFalse(any(m in text[False] for m in verdict_markers))
        for flag in (True, False):
            out = text[flag]
            self.assertIn("t3: compared 2/3 old heads", out)
            self.assertIn("t1: compared 0/1 old heads", out)
            self.assertRegex(out, r"h0: age 3 \| tasks 2/2 \| classes 4/4 \| cur lags \{'0': 500\} \| past lags \{'[12]': 250, '[12]': 250\}")
            self.assertRegex(out, r"h2: not compared \(empty\)")
            self.assertIn("per-class min/max cur", out)

    def test_per_true_task_tp_and_all_are_reported_for_every_comparison_arm(self):
        import io
        from contextlib import redirect_stdout
        log, by_task, *_, test_sizes = self.parts("e1e2")
        names = sorted({arm for arm, _ in by_task}, key=lambda a: (a != "r0", a))
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.env["report_stage4b"](log, "e1e2", names, by_task, test_sizes)
        out = buffer.getvalue()
        counts = self.env["stage4b_task_readout"](log, by_task, test_sizes)[0]
        for arm in ("r0", "m1gate", "curgate", "pastgate"):
            for true in range(4):
                ok, tp, size = counts[arm, 3, true]
                self.assertIn(f"true task {true} {arm:<8} TP {100 * tp / size:6.2f} ({tp}/{size}) All {100 * ok / size:6.2f} ({ok}/{size})", out)

    def test_extra_malformed_records_and_contradictory_refits_are_rejected(self):
        log = self.logs["e1e2"]
        def first(tag):
            return next(l for l in log.splitlines() if f"[{tag}]" in l)
        cases = {
            "truncated extra R4MAP": log + "\n[R4MAP] {\"task\": 9, \"head\"",
            "unparsed extra R4POOL": log + "\n[R4POOL] not json",
            "truncated extra R4REFIT": log + "\n[R4REFIT] {\"arm\": \"cur\"",
            "truncated R4PROV": log + "\n[R4PROV] task=9 id_bytes=",
        }
        refit = first("R4REFIT")
        record = json.loads(refit.split("[R4REFIT] ", 1)[1])
        def swap(**changes):
            new = dict(record, **changes)
            return log.replace(refit, refit.split("[R4REFIT] ", 1)[0] + "[R4REFIT] " + json.dumps(new, sort_keys=True))
        cases["equal digests"] = swap(holdout_ids_sha256=record["train_ids_sha256"])
        cases["min above max"] = swap(per_class_min=record["per_class_max"] + 1)
        cases["min/max cannot sum to 500"] = swap(per_class_min=1, per_class_max=1)
        for label, broken in cases.items():
            with self.subTest(label):
                self.assertTrue(self.errors("e1e2", broken), label)
        self.assertEqual(self.errors("e1e2"), [])

    def test_parity_rejects_duplicate_keys(self):
        base = Path(__file__).resolve().parents[2] / "hinam_log" / "New" / "18_12_26" / "retrogod_cars_round1_s1993.txt"
        if not base.is_file():
            self.skipTest("Round 1 log is not present")
        text = base.read_text(encoding="utf-8", errors="ignore")
        parity = self.env["stage4b_round1_parity"]
        self.assertEqual(parity(text, text), [])
        for tag in ("[RETRO] task=3 variant=m1gate", "[R1REFIT] ", "[R1CAL] task=2 head=1 arm=m1 ", "[RTCM] task=9 variant=r0 true=4:"):
            line = next(l for l in text.splitlines() if tag in l)
            for broken, expected in ((text + "\n" + line, "new log"), ):
                result = parity(broken, text)
                self.assertTrue(any("duplicate" in r and expected in r for r in result), (tag, result))
            self.assertTrue(any("reference log" in r for r in parity(text, text + "\n" + line)), tag)

    def test_legacy_rounds_1_to_3_stdout_is_unchanged_from_the_pre_4b_cell11(self):
        import contextlib
        import io
        import tempfile
        root = Path(__file__).resolve().parents[2]
        old_path = NOTEBOOK.parents[1] / "backups/ipynb" / (NOTEBOOK.name + ".bak_20261218_4b")
        raw = sorted((root / "hinam_log" / "New" / "18_12_26").glob("retrogod_*_round*.txt"))
        if not old_path.is_file() or len(raw) != 11:
            self.skipTest("pre-4B notebook backup or the eleven raw Round 1-3 logs are not present")
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "GOD" / "logs"
            logs.mkdir(parents=True)
            for f in raw:
                lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
                stamped = [i for i, l in enumerate(lines) if re.match(r"\d{4}-\d\d-\d\d ", l)]
                first = next(i for i in stamped if "[trainer.py] =>" in lines[i])
                block = "\n".join(lines[first:stamped[-1] + 1]) + "\n"
                field = lambda k: re.search(rf"\[trainer.py\] => {k}: (.*)", block).group(1).strip()
                name = f"{field('prefix')}_{field('seed').strip('[]')}_vit_base_patch16_224_lora_{field('logname')}_r64.log"
                (logs / name).write_text(block, encoding="utf-8")

            def run(source):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    exec(source, {"BASE_EXEC_DIR": str(logs.parent)})
                return buffer.getvalue()

            old = run("".join(json.loads(old_path.read_text(encoding="utf-8"))["cells"][10]["source"]))
            new = run(_notebook_cell("11"))
        self.assertGreater(len(old), 200000)
        self.assertIn("ROUND2 plattgate", old)
        self.assertIn("ROUND3 CUB confirmation", old)
        self.assertEqual(old, new)

    def test_cell11_loop_gates_every_interpretation_behind_parity(self):
        source = _notebook_cell("11")
        gate = source.index("_parity_ok = None")
        self.assertLess(gate, source.index("report_stage4b(_t"))
        self.assertLess(gate, source.index("report_round1(_t, names, by_task, all_metrics)\n    if stage4b_mode(names):"))
        stop = source.index("if _parity_ok is False:")
        self.assertRegex(source[stop:stop + 300], r"INVALID: 4B/4C interpretation stopped[\s\S]*continue")
        self.assertIn("verdicts=bool(_parity_ok)", source)
        self.assertIn("(stage4b_mode(names) or stage4c_mode(names)) and _parity_ok", source)
        self.assertLess(gate, source.index("report_stage4c(_t"))
        self.assertIn("ROUND1 parity PENDING", source)

    def ow2_copies_ow(self, log):
        rows = [json.loads(row) for row in re.findall(r"\[R4CREFIT\] (\{.+\})", log)]
        ow = next(r for r in rows if r["arm"] == "ow" and (r["task"], r["head"]) == (1, 0))
        ow2 = next(r for r in rows if r["arm"] == "ow2" and (r["task"], r["head"]) == (1, 0))
        return log.replace(ow2["train_ids_sha256"], ow["train_ids_sha256"])

    def test_corrupted_logs_are_rejected(self):
        log = self.logs["e1e2"]
        def edit(pattern, repl, count=1):
            new, n = re.subn(pattern, repl, log, count=count)
            self.assertGreaterEqual(n, 1, pattern)
            return new
        cases = {
            "budget": edit(r'(\[R4REFIT\] \{[^\n]*?)"budget": 500', r'\g<1>"budget": 400'),
            "overlap": edit(r'"id_overlap": 0', '"id_overlap": 1'),
            "shared flag": edit(r'"shared_with_m1": true', '"shared_with_m1": false'),
            "drop pool": re.sub(r"^.*\[R4POOL\].*$", "", log, count=1, flags=re.M),
            "drop refit": re.sub(r"^.*\[R4REFIT\].*$", "", log, count=1, flags=re.M),
            "rtask count": edit(r"(\[RTASK\] stage=3 arm=pastgate true=0 correct=)(\d+)", lambda m: m[1] + str(int(m[2]) - 1) if int(m[2]) else m[1] + "1"),
            "forgetting": edit(r"(\[RFORGET\] arm=curgate tasks=3 all_pp=)\S+", r"\g<1>9.999999"),
            "dtype": edit(r'"dtype": "float16->float32"', '"dtype": "float32->float32"'),
        }
        for label, broken in cases.items():
            with self.subTest(label):
                self.assertTrue(self.errors("e1e2", broken), label)
        e1 = self.logs["e1"] + '\n[R4POOL] {"task": 1, "head": 0}'
        self.assertTrue(any("E1 log contains E2" in e for e in self.errors("e1", e1)))

    def test_round1_parity_detects_any_change_to_the_six_old_arms(self):
        env = self.env
        base = Path(__file__).resolve().parents[2] / "hinam_log" / "New" / "18_12_26"
        logs = [base / "retrogod_cars_round1_s1993.txt", base / "retrogod_cifar100_round1_s1993.txt"]
        if not all(p.is_file() for p in logs):
            self.skipTest("Round 1 logs are not present")
        for path in logs:
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertEqual(env["stage4b_round1_parity"](text, text), [])
            line = next(l for l in text.splitlines() if "[RETRO] task=5 variant=m1gate" in l)
            self.assertTrue(env["stage4b_round1_parity"](text.replace(line, line.replace("ALL=", "ALL=9", 1)), text))
            cal = next(l for l in text.splitlines() if "[R1CAL] task=4 head=1 arm=m1 " in l)
            self.assertTrue(env["stage4b_round1_parity"](text.replace(cal, cal[:-2] + "00"), text))
            self.assertTrue(env["stage4b_round1_parity"]("", text))

    def test_round1_logs_still_validate_with_the_extended_validator(self):
        env = self.env
        base = Path(__file__).resolve().parents[2] / "hinam_log" / "New" / "18_12_26"
        for ds in ("cars", "cifar100"):
            path = base / f"retrogod_{ds}_round1_s1993.txt"
            if not path.is_file():
                self.skipTest("Round 1 logs are not present")
            text = path.read_text(encoding="utf-8", errors="ignore")
            name = f"rg_round1_1993_vit_base_patch16_224_lora_{ds}_paper_rg_round1_T10_r64.log"
            errors, names, _ = env["retro_log_errors"](text, env["RT_RE"].findall(text), name)
            self.assertEqual(errors, [], ds)
            self.assertIsNone(env["stage4b_mode"](names))

    def test_real_round1_matrices_give_the_draft_4a_directional_counts(self):
        env = self.env
        base = Path(__file__).resolve().parents[2] / "hinam_log" / "New" / "18_12_26"
        expected = {"cars": (6570, {"b1gate": (675, -806), "m1gate": (-25, -522)}),
                    "cifar100": (8947, {"b1gate": (-177, 134), "m1gate": (-647, 779)})}
        for ds, (size, arms) in expected.items():
            path = base / f"retrogod_{ds}_round1_s1993.txt"
            if not path.is_file():
                self.skipTest("Round 1 logs are not present")
            text = path.read_text(encoding="utf-8", errors="ignore")
            matrices = env["stage4b_final_matrices"](text, env["ROUND1_VARIANTS"], 10)
            self.assertEqual(sum(matrices["r0"][i][j] for i in range(9) for j in range(9)), size)
            r0 = env["stage4b_route_counts"](matrices["r0"])
            for arm, (d_b, d_f) in arms.items():
                now = env["stage4b_route_counts"](matrices[arm])
                self.assertEqual((now[3] - r0[3], now[4] - r0[4]), (d_b, d_f), (ds, arm))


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



class RetroExpandCoreTests(unittest.TestCase):
    def test_budget_boundary_and_shared_split(self):
        helper = RetroStage4BE2UnitTests()
        for current in (429, 430):
            learner = helper.learner(cur=current)
            learner._rg_e2_budget = 430
            calls, _, log = helper.run_refits(learner, 0, 3)
            self.assertEqual(len(calls), 2 if current == 430 else 0)
            for row in _records(log, "R4REFIT"):
                self.assertEqual((row["budget"], row["train"], row["holdout"], row["id_overlap"]), (430, 387, 43, 0))
            if calls:
                self.assertIs(calls[0]["schedule"], calls[1]["schedule"])
        expected = [[430], [215, 215], [144, 143, 143], [108, 108, 107, 107], [86]*5,
                    [72]*4+[71]*2, [62]*3+[61]*4, [54]*6+[53]*2]
        for k, quotas in enumerate(expected, 1):
            self.assertEqual(list(reversed(RetroMixin._rg_past_quota(list(range(k)), 430).values())), quotas)

    def test_invalid_budget_and_nonempty_destination(self):
        import tempfile
        learner = RetroMixin()
        args = dict(retro=True, rg_round1=True, rg_stage4b="e1e2")
        for budget in (429, 431, True, "430", 430.0, None):
            learner.args = dict(args, rg_e2_budget=budget)
            with self.assertRaisesRegex(ValueError, "rg_e2_budget"):
                learner._retro_init()
        learner.args = dict(args, rg_stage4b="e1", rg_e2_budget=500)
        with self.assertRaisesRegex(ValueError, "requires E2"):
            learner._retro_init()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "existing").touch()
            learner.args = dict(args, rg_dump_dir=tmp)
            with self.assertRaises(FileExistsError):
                learner._retro_init()

    def test_dump_matches_logs_rng_and_counts(self):
        import inspect
        import tempfile
        evaluator = RetroMixin._rg_evaluate
        lines, start = inspect.getsourcelines(evaluator)
        capture_line = start + next(i for i, line in enumerate(lines) if "ok_tp = head == tg_task" in line)

        def run_with_predictions(**settings):
            outputs = {}
            def trace(frame, event, _):
                if event == "line" and frame.f_lineno == capture_line:
                    local = frame.f_locals
                    outputs[local["t"], local["v"]] = (local["head"].copy(), local["cls_pred"].copy())
                return trace

            previous = sys.gettrace()
            sys.settrace(lambda frame, event, arg: trace if frame.f_code is evaluator.__code__ else None)
            try:
                log, _ = _stage_run("e1e2", n_tasks=3, per_class=220, tweak=dict(rg_e2_budget=430, **settings))
            finally:
                sys.settrace(previous)
            return log, outputs

        no_dump, expected = run_with_predictions()
        with tempfile.TemporaryDirectory() as tmp:
            dump, observed = run_with_predictions(rg_dump_dir=tmp)
            self.assertEqual(len(expected), 27)
            np.testing.assert_equal(expected, observed)
            normalize = lambda log: [_strip_time(line) for line in log.splitlines() if "[RPRED]" not in line]
            self.assertEqual(normalize(no_dump), normalize(dump))
            with np.load(Path(tmp) / "samples.npz") as samples:
                final_ids = samples["ids"]
            for stage in range(3):
                with np.load(Path(tmp) / f"stage_{stage}.npz") as data:
                    self.assertEqual(len(set(data["ids"])), len(data["ids"]))
                    np.testing.assert_array_equal(data["ids"], final_ids[:len(data["ids"])])
                    for (t, arm), (head, pred) in expected.items():
                        if t == stage:
                            np.testing.assert_array_equal(data[f"{arm}_head"], head)
                            np.testing.assert_array_equal(data[f"{arm}_prediction"], pred)
                    for line in re.findall(r"\[RTASK\] stage=%d arm=(\w+) true=(\d+) correct=(\d+) routed=(\d+) n=(\d+)" % stage, dump):
                        arm, task, correct, routed, n = line
                        mask = data["labels"] // 2 == int(task)
                        self.assertEqual(int(n), mask.sum())
                        self.assertEqual(int(correct), np.sum(mask & (data[f"{arm}_prediction"] == data["labels"])))
                        self.assertEqual(int(routed), np.sum(mask & (data[f"{arm}_head"] == int(task))))

    def test_writer_rejects_same_class_swaps_for_paths_and_arrays(self):
        for images in (np.array(["a", "b"]), np.array([[0], [1]])):
            learner = RetroMixin()
            labels = np.zeros(2, dtype=int)
            learner.data_manager = SimpleNamespace(_test_targets=labels, _test_data=images)
            class Observed:
                def __len__(self):
                    return len(self.images)
            observed = Observed()
            observed.images = images[::-1]
            learner.test_loader = SimpleNamespace(dataset=observed)
            with self.assertRaisesRegex(RuntimeError, "identities"):
                learner._rg_prediction_ids(np.arange(2), labels, 1)
            with self.assertRaisesRegex(RuntimeError, "ordered"):
                learner._rg_prediction_ids(np.array([1, 0]), labels, 1)

    def test_default_500_and_430_leave_other_arms_equal(self):
        backup = NOTEBOOK.parents[1] / "backups/GOD/utils/retro_learner.py.bak_20261220"
        default, _ = _stage_run("e1e2", n_tasks=3, per_class=250)
        if backup.is_file():
            original = {}
            exec(compile(backup.read_bytes(), str(backup), "exec"), original)
            with patch.dict(_stage_run.__globals__, RetroMixin=original["RetroMixin"]):
                before, _ = _stage_run("e1e2", n_tasks=3, per_class=250)
            self.assertEqual([_strip_time(line) for line in before.splitlines()],
                             [_strip_time(line) for line in default.splitlines()])
        explicit, _ = _stage_run("e1e2", n_tasks=3, per_class=250, tweak=dict(rg_e2_budget=500))
        budget430, learner = _stage_run("e1e2", n_tasks=3, per_class=250, tweak=dict(rg_e2_budget=430))
        self.assertEqual([_strip_time(line) for line in default.splitlines()],
                         [_strip_time(line) for line in explicit.splitlines()])
        exclude = ["curgate", "pastgate", "cur", "past"]
        self.assertEqual(_shared_lines(default, exclude), _shared_lines(budget430, exclude))
        self.assertEqual(len(learner._rg_bank_ids[2]), 500)

    @unittest.skipUnless(NOTEBOOK.is_file(), "the ignored notebook is not present")
    def test_cell11_430_requires_all_pairs_and_xr_excludes_only_e2_arms(self):
        source = _notebook_cell("11")
        import hashlib
        import math
        from collections import Counter
        env = dict(json=json, re=re, math=math, hashlib=hashlib, Counter=Counter, ceil=math.ceil, floor=math.floor)
        exec(source[source.index("RT_RE  ="):source.index("_rt_hdr =")], env)
        log, _ = _stage_run("e1e2", n_tasks=10, per_class=250, bs=256,
                            tweak=dict(rg_e2_budget=430, rg_epochs=5, rg_pseudo_per_class=200))
        rows = {(v, int(t)): (t, v, *rest) for t, v, *rest in env["RT_RE"].findall(log)}
        mode = "\n".join(f"[MODE] task {t+1}/10 | classes fixture | all={rows['r0', t][4]}" for t in range(10))
        log = log + "\n" + mode
        validate = lambda text: env["stage4b_log_errors"](text, "e1e2", rows, [2]*10, [500]*10, [32]*10, 430)
        self.assertEqual(validate(log), [])
        bad_budget = "\n".join(line.replace('"budget": 430', '"budget": 500') if "[R4REFIT]" in line else line
                               for line in log.splitlines())
        self.assertTrue(validate(bad_budget))
        missing = "\n".join(line for line in log.splitlines() if not ('[R4REFIT]' in line and '"task": 2' in line))
        self.assertTrue(validate(missing))
        parity = env["stage4b_round1_parity"]
        self.assertEqual(parity(log, log.replace("variant=curgate total:", "variant=pastgate total:", 1), xr=True), [])
        self.assertTrue(parity(log, log.replace("variant=m1ncgate total:", "variant=pastgate total:", 1), xr=True))


if __name__ == "__main__":
    unittest.main()


class RetroStage4CFlagTests(unittest.TestCase):
    def init(self, **kwargs):
        learner = RetroMixin()
        learner.args = dict(seed=1, retro=True, rg_round1=True, **kwargs)
        learner._retro_init()
        return learner

    def test_default_off_and_flag_is_validated(self):
        self.assertIsNone(self.init()._rg_stage4c)
        self.assertFalse(self.init()._rg_c1b)
        self.assertTrue(self.init(rg_stage4c="c1b")._rg_c1b)
        with self.assertRaisesRegex(ValueError, "must be 'c1b'"):
            self.init(rg_stage4c="c2")
        learner = RetroMixin()
        learner.args = dict(seed=1, retro=True, rg_stage4c="c1b")
        with self.assertRaisesRegex(ValueError, "requires retro and rg_round1"):
            learner._retro_init()

    def test_conflicts_and_bank_settings_are_rejected(self):
        for bad in (dict(rg_stage4b="e1"), dict(rg_score_only=True), dict(rg_round3=True, dataset="cub")):
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self.init(rg_stage4c="c1b", **bad)
        for bad in (dict(rg_ood_bank=False), dict(rg_bank_per_task=400), dict(rg_val_frac=0.2)):
            with self.assertRaisesRegex(ValueError, "requires the OOD bank"):
                self.init(rg_stage4c="c1b", **bad)
        learner = RetroMixin()
        learner.args = dict(seed=1, retro=True, rg_round1=True, rg_stage4c="c1b")
        learner._ns_on = True
        with self.assertRaisesRegex(ValueError, "NullSplit off"):
            learner._retro_init()

    def test_arms_are_rejected_when_the_flag_is_off_and_arm_set_is_exact(self):
        for flag in (False, True):
            learner = RetroMixin()
            learner.args = dict(seed=1, retro=True, rg_round1=flag, rg_variants=_OLD_ARMS + ["owgate"])
            learner._retro_init()
            learner._cur_task = 0
            with self.assertRaisesRegex(ValueError, "require rg_stage4c"):
                learner._retro_after_task()
        for variants in (_OLD_ARMS + _C1B_ARMS[:3], _OLD_ARMS + _C1B_ARMS + ["curgate"]):
            learner = RetroMixin()
            learner.args = dict(seed=1, retro=True, rg_round1=True, rg_stage4c="c1b", rg_variants=variants)
            learner._retro_init()
            learner._cur_task, learner._network = 0, SimpleNamespace()
            learner.data_manager = SimpleNamespace(nb_tasks=3)
            with self.assertRaises(ValueError):
                learner._retro_after_task()


class RetroStage4CSpecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log, cls.learner = _stage_run("c1b", n_tasks=4, per_class=300, **_C1B_KW)

    def spec(self, j, t):
        return self.learner._rg_c1b_specs(j, t)

    def test_sources_quotas_and_remainder_follow_the_design(self):
        spec = self.spec(1, 3)
        self.assertEqual([u for u, _ in spec["ow"]], [2, 3])
        self.assertEqual([u for u, _ in spec["tw"]], [0, 2, 3])
        self.assertEqual({u: len(p) for u, p in spec["ow"]}, {2: 250, 3: 250})
        self.assertEqual({u: len(p) for u, p in spec["tw"]}, {0: 166, 2: 167, 3: 167})
        self.assertEqual({u: len(p) for u, p in spec["twplus"]}, {2: 250, 3: 250, 0: 500})
        self.assertEqual([u for u, _ in spec["twplus"]], [2, 3, 0])
        self.assertEqual({u: len(p) for u, p in spec["ow2"]}, {2: 250, 3: 250})
        self.assertEqual({u: len(p) for u, p in self.spec(2, 3)["ow"]}, {3: 500})

    def test_ow_rows_are_a_bank_prefix_and_ow2_is_disjoint_from_ow_when_rows_remain(self):
        learner = self.learner
        for u, positions in self.spec(0, 3)["ow"]:
            self.assertEqual(positions, learner._rg_c1b_order(u, 241)[:len(positions)])
            self.assertEqual(len(learner._rg_bank[0][u]), 500)
        for (u, ow), (_, ow2) in zip(self.spec(1, 3)["ow"], self.spec(1, 3)["ow2"]):
            self.assertEqual(len(ow), len(ow2))
            self.assertFalse(set(ow) & set(ow2))
        # 600 sampled images, quota 500: only 100 spare rows, so 400 rows must overlap with ow
        positions = learner._rg_c1b_ow2_positions(3, 500)
        used = set(learner._rg_c1b_order(3, 241)[:500])
        self.assertEqual((len(positions), sum(p in used for p in positions)), (500, 400))

    def test_order_is_class_round_robin_and_reproduces_the_bank_selection(self):
        learner = self.learner
        for u in range(1, 4):
            order = learner._rg_c1b_order(u, 241)
            _, idx, labels = learner._rg_c1b_subsample(u)
            self.assertEqual(sorted(order), list(range(len(labels))))
            counts = torch.bincount(labels[order[:500]] - labels.min())
            self.assertLessEqual(int(counts.max() - counts.min()), 1)
            self.assertTrue(torch.equal(learner._rg_bank_ids[u] & ((1 << 40) - 1), torch.as_tensor(idx[order[:500]])))

    def test_oracle_extraction_of_a_banked_task_reproduces_the_bank(self):
        from utils import retro as R
        learner = self.learner
        u, j = 3, 1
        positions = learner._rg_c1b_order(u, 241)[:20]
        ds, idx, _ = learner._rg_c1b_subsample(u)
        loader = DataLoader(torch.utils.data.Subset(ds, positions), batch_size=8, shuffle=False)
        z, _, ids = R.extract_path_feats(learner._network.backbone, loader, "cpu", [j], return_ids=True)
        self.assertTrue(torch.equal(z[j].half(), learner._rg_bank[j][u][:20]))
        self.assertTrue(np.array_equal(np.asarray(ids), idx[positions]))

    def test_too_small_a_task_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "only 600 sampled images, quota is 601"):
            self.learner._rg_c1b_take(1, 601)


class RetroStage4CRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_log, _ = _stage_run(None, n_tasks=4, per_class=300, **_C1B_KW)
        cls.log, cls.learner = _stage_run("c1b", n_tasks=4, per_class=300, **_C1B_KW)

    def by_pair(self):
        out = {}
        for r in _records(self.log, "R4CREFIT"):
            out.setdefault((r["task"], r["head"]), {})[r["arm"]] = r
        return out

    def test_every_old_head_is_refitted_by_four_arms_with_the_designed_budgets(self):
        pairs = self.by_pair()
        self.assertEqual(sorted(pairs), [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
        for (t, j), arms in pairs.items():
            self.assertEqual(set(arms), {"ow", "tw", "twplus", "ow2"})
            for name in ("ow", "tw", "ow2"):
                r = arms[name]
                self.assertEqual((r["pool"], r["train"], r["holdout"], r["id_overlap"]), (500, 450, 50, 0), (t, j, name))
            plus = arms["twplus"]
            self.assertEqual((plus["pool"], plus["train"], plus["holdout"]), (1000, 900, 100) if j else (500, 450, 50))
            self.assertEqual(arms["ow"]["k"], t - j)
            self.assertEqual(arms["tw"]["k"], t)
            self.assertEqual(sum(arms["ow"]["sources"].values()), 500)
            self.assertEqual(set(arms["tw"]["sources"]), {str(u) for u in range(t + 1) if u != j})

    def test_schedules_match_where_required(self):
        for (t, j), arms in self.by_pair().items():
            ref = (arms["ow"]["updates"], arms["ow"]["pseudo_sha256"], arms["ow"]["index_sha256"])
            self.assertEqual((arms["tw"]["updates"], arms["tw"]["pseudo_sha256"], arms["tw"]["index_sha256"]), ref)
            self.assertEqual(arms["ow2"]["updates"], ref[0])
            self.assertNotEqual((arms["ow2"]["pseudo_sha256"], arms["ow2"]["index_sha256"]), ref[1:])
            self.assertEqual(arms["twplus"]["updates"], ref[0])
            if j:
                self.assertNotEqual(arms["twplus"]["index_sha256"], ref[2])
            else:
                self.assertEqual(arms["twplus"]["pseudo_sha256"], ref[1])

    def test_ow2_differs_from_ow_and_head0_pools_of_ow_tw_twplus_are_identical(self):
        for (t, j), arms in self.by_pair().items():
            self.assertNotEqual(arms["ow2"]["train_ids_sha256"], arms["ow"]["train_ids_sha256"])
            self.assertIsNone(arms["ow"]["shared_with_ow"])
            if j == 0:
                for name in ("tw", "twplus"):
                    self.assertEqual(arms[name]["train_ids_sha256"], arms["ow"]["train_ids_sha256"])
                    self.assertEqual(arms[name]["mapping_sha256"], arms["ow"]["mapping_sha256"])
            else:
                self.assertNotEqual(arms["tw"]["train_ids_sha256"], arms["ow"]["train_ids_sha256"])
        self.assertEqual(len(re.findall(r"\[R4C0\] task=\d pools_equal=1 mapping_equal=1", self.log)), 3)

    def test_earlier_task_negatives_are_only_in_two_way_arms(self):
        for (t, j), arms in self.by_pair().items():
            for name in ("ow", "ow2"):
                self.assertTrue(all(int(u) > j for u in arms[name]["sources"]))
            self.assertEqual(any(int(u) < j for u in arms["tw"]["sources"]), j > 0)
            self.assertEqual(any(int(u) < j for u in arms["twplus"]["sources"]), j > 0)

    def test_roundtrip_and_oracle_cost_lines_are_logged(self):
        rt = re.findall(r"\[R4CRT\] task=(\d) head=(\d) source=(\d) n=8 rel_max=(\S+) ids_match=1", self.log)
        self.assertEqual({int(t) for t, *_ in rt}, {2, 3})
        self.assertTrue(all(float(r[3]) <= 1e-2 for r in rt))
        self.assertEqual(len(re.findall(r"\[R4CORACLE\]", self.log)), 3)

    def test_old_arms_match_round1_and_new_arms_equal_r0_at_stage_0_and_1(self):
        arms = _C1B_ARMS + ["ow", "tw", "twplus", "ow2"]
        self.assertEqual(_shared_lines(self.base_log, arms), _shared_lines(self.log, arms))
        self.assertEqual(len(re.findall(r"\[RETRO\]", self.log)), 10 * 4)
        rows = {}
        for m in re.finditer(r"\[RETRO\] task=([01]) variant=(\S+) (total: .+)", self.log):
            rows.setdefault(m[1], {})[m[2]] = m[3]
        for task in "01":
            for arm in _C1B_ARMS:
                self.assertEqual(rows[task][arm], rows[task]["r0"])

    def test_no_4b_records_and_provenance_keys_are_kept(self):
        for tag in ("R4POOL", "R4REFIT", "R4MAP", "R4PROV"):
            self.assertNotIn(f"[{tag}]", self.log)
        for u in range(1, 4):
            self.assertEqual(len(self.learner._rg_bank_ids[u]), 500)


@unittest.skipUnless(NOTEBOOK.is_file(), "the ignored notebook is not present")
class RetroStage4CValidatorTests(unittest.TestCase):
    """CELL 11 validator and report for C1(b), run on a four-task CPU fixture log."""

    @classmethod
    def setUpClass(cls):
        import math
        import hashlib
        from collections import Counter
        from math import ceil, floor
        source = _notebook_cell("11").splitlines(keepends=True)
        wp_definition = next(line for line in source if line.startswith("WP_RE"))
        start = next(i for i, line in enumerate(source) if line.startswith("RT_RE"))
        end = next(i for i, line in enumerate(source) if line.startswith("_rt_hdr = "))
        cls.env = dict(re=re, json=json, math=math, hashlib=hashlib, Counter=Counter, ceil=ceil, floor=floor)
        exec(wp_definition + "".join(source[start:end]), cls.env)
        # steps_id = ceil(2 * 400 / 256) = 4 = ceil(900 / 256): the fixture reproduces the production relation of the step floors
        provenance = dict(dataset="cars", seed=1993, full_config=dict(rg_n_ood=2000))
        log, _ = _stage_run("c1b", n_tasks=4, per_class=300, bs=256,
                            tweak=dict(rg_epochs=5, rg_pseudo_per_class=400, rg_provenance=provenance))
        cls.log = "\n".join(line.split(":root:", 1)[-1] for line in log.splitlines())

    def errors(self, log=None):
        log = log or self.log
        by_task = {(row[1], int(row[0])): row for row in self.env["RT_RE"].findall(log)}
        meta, = self.env["round1_json"](log, "R1META")
        order = meta["class_order"]
        train_by_class = meta["train_counts"]
        train_sizes = [sum(train_by_class[label] for label in order[i:i + 2]) for i in range(0, len(order), 2)]
        # 4 matches the fixture's 2 classes * 400 pseudo-IDs for the step floor.
        return self.env["stage4c_log_errors"](log, by_task, [4] * 4, train_sizes, [32] * 4, meta)

    def test_arm_set_is_exact(self):
        env = self.env
        new = {"owgate", "twgate", "twplusgate", "ow2gate"}
        self.assertEqual(env["stage4c_mode"](env["ROUND1_VARIANTS"] | new), "c1b")
        for bad in (env["ROUND1_VARIANTS"], env["ROUND1_VARIANTS"] | {"owgate"}, env["ROUND1_VARIANTS"] | new | {"curgate"},
                    env["ROUND2_VARIANTS"] | new, {"r0", "m1gate"} | new):
            self.assertIsNone(env["stage4c_mode"](bad))
        self.assertIsNone(env["stage4b_mode"](env["ROUND1_VARIANTS"] | new))
        partial = "[RCFG] nb_tasks=10 variants=r0,b1gate,b1realgate,m1idgate,m1synthgate,m1gate,owgate"
        self.assertIn("STAGE4C requires", env["retro_log_errors"](partial, [])[0][0])

    def test_complete_fixture_log_validates_and_reports(self):
        import io
        from contextlib import redirect_stdout
        self.assertEqual(self.errors(), [])
        by_task = {(row[1], int(row[0])): row for row in self.env["RT_RE"].findall(self.log)}
        names = sorted({arm for arm, _ in by_task}, key=lambda a: (a != "r0", a))
        for flag in (True, False):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.env["report_stage4c"](self.log, names, by_task, [32] * 4, verdicts=flag)
            out = buffer.getvalue()
            for label in ("twgate - owgate (main)", "twplusgate - owgate", "ow2gate - owgate (resampled rows + separate refit schedule)",
                          "owgate - m1idgate (4A reproduction)", "head 0: pools equal at every stage", "ow2 rows shared with ow",
                          "Per receiving head v", "h0:", "h2:", "exploratory"):
                self.assertIn(label, out)
            self.assertIn("Cars seed 1993 is descriptive", out)
            self.assertNotIn("Go condition", out)

    def test_identical_qualifying_contrasts_only_trigger_go_for_verified_cifar100_1993(self):
        import io
        from contextlib import redirect_stdout

        reference = [[100 if true == head else 0 for head in range(10)] for true in range(10)]
        reference[0][7] = 10
        reference[1][0] = 5
        ow = [row.copy() for row in reference]
        ow[0][0], ow[0][1], ow[0][7], ow[0][8] = 80, 20, 0, 10
        ow[1][0], ow[1][1] = 0, 105
        ow[7][7], ow[7][8] = 90, 10
        tw = [row.copy() for row in ow]
        tw[0][0] += tw[0][1]
        tw[0][1] = 0
        matrices = dict(r0=reference, m1idgate=reference, m1gate=reference, owgate=ow,
                        ow2gate=ow, twgate=tw, twplusgate=tw)
        test_sizes = list(map(sum, reference))
        counts = {(arm, stage, true): (matrix[true][true],) for arm, matrix in matrices.items()
                  for stage in range(len(test_sizes)) for true in range(stage + 1)}

        for dataset, seed, parity_ok, eligible in (("cars", 1993, True, False),
                                                   ("cifar100", 1993, True, True),
                                                   ("cifar100", 1993, False, False),
                                                   ("cifar100", 1994, True, False)):
            with self.subTest(dataset=dataset, seed=seed, parity_ok=parity_ok):
                provenance = dict(dataset=dataset, seed=seed)
                log = re.sub(r"\[R1META\] \{[^\n]*\}", "[R1META] " + json.dumps(dict(provenance=provenance)), self.log)
                buffer = io.StringIO()
                with patch.dict(self.env, stage4b_task_readout=lambda *_: (counts, None),
                                stage4b_final_matrices=lambda *_: matrices), redirect_stdout(buffer):
                    self.env["report_stage4c"](log, list(matrices), {}, test_sizes, verdicts=parity_ok)
                out = buffer.getvalue()
                # The nearest heads contribute -10 and +20, so positive parts give 20/40 exactly.
                self.assertIn("Positive dF_v at the two nearest old heads for owgate - m1idgate: 20/40", out)
                self.assertIn("h7:dF-10", out)
                self.assertIn("h8:dF+20", out)
                self.assertIn("dF(tw-ow) = -2.19% Q_old | |dF(ow2-ow)| = 0.00% Q_old", out)
                if eligible:
                    self.assertIn("ow reproduces the 4A pattern: yes", out)
                    self.assertIn("Go condition for seeds 1994-1995 (evaluated on CIFAR-100): MET", out)
                else:
                    self.assertNotIn("ow reproduces the 4A pattern", out)
                    self.assertNotIn("Go condition", out)

    def test_ow2_overlap_must_equal_the_minimum_at_each_old_head(self):
        self.assertEqual(self.errors(), [])
        rows = {(r["task"], r["head"]): r for r in _records(self.log, "R4CREFIT") if r["arm"] == "ow2"}
        self.assertEqual({key: r["shared_with_ow"] for key, r in rows.items()},
                         {(1, 0): 400, (2, 0): 0, (2, 1): 400, (3, 0): 0, (3, 1): 0, (3, 2): 400})
        for task, head, minimum in ((1, 0, 400), (3, 2, 400), (3, 1, 0)):
            for value in (minimum - 1, minimum + 1, None):
                with self.subTest(task=task, head=head, value=value):
                    row = rows[task, head]
                    original = "[R4CREFIT] " + json.dumps(row, sort_keys=True)
                    mutated = "[R4CREFIT] " + json.dumps(dict(row, shared_with_ow=value), sort_keys=True)
                    broken = self.log.replace(original, mutated)
                    self.assertNotEqual(self.log, broken)
                    self.assertIn(f"STAGE4C t{task} h{head} ow2 shared rows {value!r}, expected {minimum}", self.errors(broken))

        # With the same eligible row count, CIFAR-100's independent zero-overlap rule still applies.
        cifar = self.log.replace('"dataset": "cars"', '"dataset": "cifar100"')
        self.assertIn("STAGE4C t1 h0 CIFAR-100 requires zero ow2 shared rows", self.errors(cifar))

    def ow2_copies_ow(self, log):
        rows = [json.loads(row) for row in re.findall(r"\[R4CREFIT\] (\{.+\})", log)]
        ow = next(r for r in rows if r["arm"] == "ow" and (r["task"], r["head"]) == (1, 0))
        ow2 = next(r for r in rows if r["arm"] == "ow2" and (r["task"], r["head"]) == (1, 0))
        return log.replace(ow2["train_ids_sha256"], ow["train_ids_sha256"])

    def test_corrupted_logs_are_rejected(self):
        log = self.log

        def edit(pattern, repl, count=1):
            new, n = re.subn(pattern, repl, log, count=count)
            self.assertGreaterEqual(n, 1, pattern)
            return new

        cases = {
            "pool size": edit(r'"pool": 500', '"pool": 400'),
            "overlap": edit(r'"id_overlap": 0', '"id_overlap": 1'),
            "quota": edit(r'(\[R4CREFIT\] \{[^\n]*?"sources": \{)"1": 250', r'\g<1>"1": 249'),
            "updates": edit(r'(\[R4CREFIT\] \{[^\n]*?"updates": )20', r'\g<1>21'),
            "ow2 equals ow": self.ow2_copies_ow(log),
            "drop refit": re.sub(r"^.*\[R4CREFIT\].*$", "", log, count=1, flags=re.M),
            "head-0 pools": edit(r"pools_equal=1", "pools_equal=0"),
            "round trip": edit(r"ids_match=1", "ids_match=0"),
            "round trip tolerance": edit(r"(\[R4CRT\] task=\d head=\d source=\d n=8 rel_max=)\S+", r"\g<1>5.0e-02"),
            "drop oracle cost": re.sub(r"^.*\[R4CORACLE\].*$", "", log, count=1, flags=re.M),
            "4b record": log + '\n[R4POOL] {"task": 1, "head": 0}',
            "rtask count": edit(r"(\[RTASK\] stage=3 arm=twgate true=0 correct=)(\d+)",
                                lambda m: m[1] + str(int(m[2]) - 1) if int(m[2]) else m[1] + "1"),
        }
        for label, broken in cases.items():
            with self.subTest(label):
                self.assertTrue(self.errors(broken), label)
