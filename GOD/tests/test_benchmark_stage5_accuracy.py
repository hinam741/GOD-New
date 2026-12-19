"""Synthetic CPU checks. Run with python -B -m unittest GOD.tests.test_benchmark_stage5_accuracy."""

import contextlib
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from tools import benchmark_stage5_accuracy as bench


def samples(split, count, classes):
    return [
        dict(sample_id=f"{split}-{i}", split=split, path=f"{split}/{i}.jpg",
             original_class=i % classes, sha256=hashlib.sha256(f"{split}-{i}".encode()).hexdigest())
        for i in range(count)
    ]


def predictions_for(protocol):
    return [[dict(sample_id=sample_id, prediction=label) for sample_id, label in truth.items()]
            for truth in protocol[1]]


class Stage5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = samples("train", 8144, 196)
        cls.test = samples("test", 8041, 196)
        cls.data = dict(dataset="cars", samples=cls.train + cls.test)
        cls.orders = [random.Random(seed).sample(range(196), 196) for seed in bench.PRIMARY_SEEDS]
        cls.order_pins = tuple(hashlib.sha256(json.dumps(order).encode()).hexdigest()
                               for order in cls.orders)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.checkpoint = Path(tmp.name) / "checkpoint"
        self.payload = b"a" * (2**20) + b"synthetic checkpoint"
        self.checkpoint.write_bytes(self.payload)
        self.expected_digest = hashlib.sha256(self.payload).hexdigest()
        checkpoint_patch = patch.object(bench, "CHECKPOINT_SHA256", self.expected_digest)
        order_patch = patch.dict(bench.CLASS_ORDER_SHA256, {196: self.order_pins})
        for fixture in (checkpoint_patch, order_patch):
            fixture.start()
            self.addCleanup(fixture.stop)

    def phase(self, seed=1993, method="M1-gate", phase="G+"):
        order = self.orders[seed - 1993]
        reportable = phase in bench.REPORTING_PHASES
        evaluation = self.test
        if not reportable:
            # Cars classes in this fixture contain 41 or 42 records, both yielding eight.
            evaluation = self.train[:8 * 196]
        data = self.data if reportable else dict(dataset="cars", samples=self.train)
        counts = []
        for end in (*range(20, 181, 20), 196):
            seen = set(order[:end])
            counts.append(sum(row["original_class"] in seen for row in evaluation))
        phase_manifest = dict(
            phase=phase, method=method, dataset="cars", seed=seed, eval_split="test" if reportable else "validation",
            reportable=reportable, checkpoint_sha256=self.expected_digest,
            data_sha256=bench.canonical_data_sha256(data), class_order=order, task_sizes=[20] * 9 + [16],
            stage_eval_counts=counts,
        )
        if not reportable:
            phase_manifest.update(validation_seed=2026,
                                  train_fit_ids=[row["sample_id"] for row in self.train[len(evaluation):]],
                                  validation_ids=[row["sample_id"] for row in evaluation])
        return phase_manifest, data

    def check(self, phase, data):
        return bench.check_protocol(phase, data, self.checkpoint)

    def test_full_checkpoint_digest_and_tail_corruption(self):
        self.assertEqual(bench.verify_checkpoint(self.checkpoint), self.expected_digest)
        self.checkpoint.write_bytes(self.payload[:-1] + b"!")
        with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
            bench.verify_checkpoint(self.checkpoint)
        self.checkpoint.write_bytes(self.payload)
        with patch.object(bench, "CHECKPOINT_SHA256", self.expected_digest[:12]):
            with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
                bench.verify_checkpoint(self.checkpoint)

    def test_cars_last_16_and_stage_micro_then_equal_stage_mean(self):
        phase, data = self.phase()
        protocol = self.check(phase, data)
        self.assertEqual(protocol[0]["task_sizes"], [20] * 9 + [16])
        self.assertEqual(set(protocol[1][-1].values()) - set(protocol[1][-2].values()),
                         set(phase["class_order"][-16:]))
        predictions = predictions_for(protocol)
        for row in predictions[0]:
            row["prediction"] = phase["class_order"][0]
        predictions[-1][0]["prediction"] = (predictions[-1][0]["prediction"] + 1) % 196
        score = bench.score_predictions(protocol, predictions)
        correct = sum(row["original_class"] == phase["class_order"][0] for row in self.test)
        first = 100 * correct / phase["stage_eval_counts"][0]
        final = 100 * 8040 / 8041
        self.assertEqual((score["stages"][0]["c_t"], score["stages"][0]["n_t"]),
                         (correct, phase["stage_eval_counts"][0]))
        self.assertAlmostEqual(score["stages"][0]["A_t"], first)
        self.assertAlmostEqual(score["Abar"], (first + 8 * 100 + final) / 10)
        self.assertAlmostEqual(score["AT"], final)
        self.assertEqual(score["stages"][-1]["n_t"], 8041)

    def test_prediction_rows_reject_missing_extra_duplicate_and_unseen(self):
        phase, data = self.phase()
        protocol = self.check(phase, data)
        predictions = predictions_for(protocol)
        first, *later = predictions
        for label, changed, message in (
            ("missing", first[1:], "missing prediction IDs"),
            ("duplicate", first + first[:1], "duplicate sample ID"),
            ("future", [dict(first[0], sample_id=next(iter(protocol[1][-1].keys() - protocol[1][0].keys()))),
                        *first[1:]], "unexpected or duplicate"),
            ("unseen", [dict(first[0], prediction=phase["class_order"][20]), *first[1:]], "outside seen"),
            ("bool", [dict(first[0], prediction=True), *first[1:]], "outside seen"),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, message):
                bench.score_predictions(protocol, [changed, *later])
        with self.assertRaisesRegex(ValueError, "exactly ten"):
            bench.score_predictions(protocol, predictions[:-1])

    def test_canonical_identity_and_invalid_manifests(self):
        phase, data = self.phase()
        reversed_data = dict(data, samples=list(reversed(data["samples"])))
        self.assertEqual(self.check(phase, reversed_data)[0]["data_sha256"], phase["data_sha256"])
        first, *rest = data["samples"]
        for replacement, error in (
            (dict(first, sample_id=rest[-1]["sample_id"]), "duplicate sample ID"),
            (dict(first, original_class=True), "invalid original class"),
            (dict(first, split="validation"), "split conflicts"),
            (dict(first, path="../outside.jpg"), "invalid relative sample path"),
            (dict(first, path=rest[-1]["path"]), "duplicate sample path"),
            (dict(first, sha256="a" * 12), "invalid content SHA-256"),
            (dict(first, sha256="a" * 64), "canonical data manifest SHA-256"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.check(phase, dict(data, samples=[replacement, *rest]))
        with self.assertRaisesRegex(ValueError, "incorrect train sample count"):
            self.check(phase, dict(data, samples=rest))
        for changes, error in (
            (dict(seed=1996), "invalid seed"),
            (dict(class_order=self.orders[1]), "class order"),
            (dict(task_sizes=[20] * 10), "task sizes"),
            (dict(stage_eval_counts=[1] * 10), "stage evaluation counts"),
            (dict(checkpoint_sha256=self.expected_digest[:12]), "checkpoint manifest pin"),
            (dict(method="EASE"), "phase conflicts with method"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                self.check(dict(phase, **changes), data)

    def test_selection_does_not_open_sample_paths_and_is_excluded(self):
        for category in ("S", "V"):
            with self.subTest(category=category):
                phase, data = self.phase(method="EASE", phase=category)
                with patch.object(Path, "open", wraps=self.checkpoint.open) as open_file:
                    protocol = self.check(phase, data)
                    open_file.assert_called_once_with("rb")
                score = bench.score_predictions(protocol, predictions_for(protocol))
                self.assertFalse(score["reportable"])
                self.assertEqual(score["eval_split"], "validation")
                self.assertEqual(set(protocol[1][-1]), set(phase["validation_ids"]))
                self.assertEqual(score["validation_ids_sha256"], bench.json_sha256(sorted(phase["validation_ids"])))
                with self.assertRaisesRegex(ValueError, "reportable test scores"):
                    bench.aggregate_scores([score])
                with self.assertRaisesRegex(ValueError, "reportable test scores"):
                    bench.aggregate_scores([dict(score, reportable=True, eval_split="test")])
                with patch.object(Path, "open", side_effect=AssertionError("unexpected file access")):
                    extra_fit_id = phase["validation_ids"][0]
                    for changes, inventory, error in (
                        ({}, self.data, "split conflicts"),
                        (dict(eval_split="test"), data, "eval_split"),
                        (dict(reportable=True), data, "reportable flag"),
                        (dict(train_fit_ids=phase["train_fit_ids"] + phase["validation_ids"][:1]), data,
                         "disjoint partition"),
                        (dict(validation_ids=phase["validation_ids"] + [self.test[0]["sample_id"]]), data,
                         "non-train ID"),
                        (dict(train_fit_ids=phase["train_fit_ids"] + [extra_fit_id],
                              validation_ids=phase["validation_ids"][1:]), data,
                         "class 0: stratified validation quota"),
                    ):
                        with self.assertRaisesRegex(ValueError, error):
                            self.check(dict(phase, **changes), inventory)

    def test_stratified_quota_caps_two_sample_class_and_rounds_nearest(self):
        class_sizes = [2, 7, 8, 13]
        train = {f"{label}-{i}": {"original_class": label}
                 for label, count in enumerate(class_sizes) for i in range(count)}
        quotas = [1, 1, 2, 3]
        ids = [f"{label}-{i}" for label, quota in enumerate(quotas) for i in range(quota)]
        phase = dict(validation_seed=2026, validation_ids=ids, train_fit_ids=sorted(train.keys() - set(ids)))
        selected, _, _ = bench.selection_ids(phase, train, len(class_sizes))
        self.assertEqual(Counter(train[sample_id]["original_class"] for sample_id in selected),
                         dict(enumerate(quotas)))
        wrong_seed = dict(phase, validation_seed=1993)
        with self.assertRaisesRegex(ValueError, "validation seed 2026"):
            bench.selection_ids(wrong_seed, train, len(class_sizes))
        no_fit_for_small_class = dict(phase, validation_ids=ids + ["0-1"],
                                      train_fit_ids=sorted(train.keys() - set(ids) - {"0-1"}))
        with self.assertRaisesRegex(ValueError, "incomplete class coverage in train_fit_ids"):
            bench.selection_ids(no_fit_for_small_class, train, len(class_sizes))

    def test_paired_stats_and_exact_parity_with_different_seed_orders(self):
        rows = []
        for index, seed in enumerate(bench.PRIMARY_SEEDS):
            for method, category in (("M1-gate", "G+"), ("SD-LoRA", "E1")):
                phase, data = self.phase(seed, method, category)
                protocol = self.check(phase, data)
                predictions = predictions_for(protocol)
                errors = (0, 2, 1)[index] if method == "M1-gate" else 1
                for row in predictions[-1][:errors]:
                    row["prediction"] = (row["prediction"] + 1) % 196
                rows.append(bench.score_predictions(protocol, predictions))
        report = bench.aggregate_scores(list(reversed(rows)))
        self.assertEqual(report["supplementary"], {})
        cars = report["primary"]["cars"]
        delta = 100 / 8041
        paired = cars["m1_gate_minus"]["SD-LoRA"]
        for metric, gain in (("AT", delta), ("Abar", delta / 10)):
            self.assertEqual(list(paired[metric]["by_seed"]), [1993, 1994, 1995])
            for actual, expected in zip(paired[metric]["by_seed"].values(), (gain, -gain, 0)):
                self.assertAlmostEqual(actual, expected)
            self.assertEqual(paired[metric]["positive_count"], 1)
            self.assertAlmostEqual(paired[metric]["mean"], 0)
            self.assertAlmostEqual(paired[metric]["sample_sd"], gain)
        self.assertAlmostEqual(cars["methods"]["M1-gate"]["AT"]["mean"], 100 - delta)
        self.assertAlmostEqual(cars["methods"]["M1-gate"]["AT"]["sample_sd"], delta)
        unmatched = dict(rows[0], data_sha256="a" * 64)
        wrong_order = dict(rows[0], class_order_sha256=rows[2]["class_order_sha256"])
        first, *later = rows[0]["stages"]
        no_predictions = dict(rows[0], stages=[dict(first, predictions=[]), *later])
        for invalid_rows, error in (
            (rows[1:], "exact seed triplet"),
            (rows + rows[:1], "duplicate score"),
            ([unmatched, *rows[1:]], "incomparable canonical data"),
            ([wrong_order, *rows[1:]], "incorrect class order"),
            ([dict(rows[0], Abar=0), *rows[1:]], "inconsistent run accuracy"),
            ([no_predictions, *rows[1:]], "missing scored predictions"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                bench.aggregate_scores(invalid_rows)

    def test_cub_triplets_are_supplementary(self):
        train, test = samples("train", 5994, 200), samples("test", 5794, 200)
        data = dict(dataset="cub", samples=train + test)
        data_sha = bench.canonical_data_sha256(data)
        orders = [random.Random(seed).sample(range(200), 200) for seed in bench.CUB_SEEDS]
        pins = tuple(hashlib.sha256(json.dumps(order).encode()).hexdigest() for order in orders)
        rows = []
        with patch.dict(bench.CLASS_ORDER_SHA256, {"cub": pins}):
            for seed, order in zip(bench.CUB_SEEDS, orders):
                counts = []
                for end in range(20, 201, 20):
                    seen = set(order[:end])
                    counts.append(sum(row["original_class"] in seen for row in test))
                phase = dict(dataset="cub", seed=seed, class_order=order, task_sizes=[20] * 10,
                             stage_eval_counts=counts, eval_split="test", reportable=True,
                             checkpoint_sha256=self.expected_digest, data_sha256=data_sha)
                for method, category in (("M1-gate", "G+"), ("EASE", "E2")):
                    protocol = self.check(dict(phase, phase=category, method=method), data)
                    rows.append(bench.score_predictions(protocol, predictions_for(protocol)))
                with self.assertRaisesRegex(ValueError, "external reporting phase"):
                    self.check(dict(phase, phase="E1", method="EASE"), data)
                with self.assertRaisesRegex(ValueError, "invalid seed for cub"):
                    self.check(dict(phase, phase="E2", method="EASE", seed=1993), data)
            summary = bench.aggregate_scores(rows)
        self.assertEqual(summary["primary"], {})
        cub = summary["supplementary"]["cub"]
        self.assertEqual(cub["methods"]["EASE"]["AT"], {"mean": 100, "sample_sd": 0})
        self.assertEqual(cub["m1_gate_minus"]["EASE"]["Abar"]["by_seed"], dict.fromkeys(bench.CUB_SEEDS, 0))

    def test_cli_check_reads_only_explicit_inputs(self):
        phase, data = self.phase()
        files = []
        for name, value in (("phase.json", phase), ("data.json", data)):
            path = self.checkpoint.with_name(name)
            path.write_text(json.dumps(value), encoding="utf-8")
            files.append(str(path))
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            bench.main(["check", *files, str(self.checkpoint)])
        self.assertEqual(json.loads(stdout.getvalue())["data_sha256"], phase["data_sha256"])


if __name__ == "__main__":
    unittest.main()
