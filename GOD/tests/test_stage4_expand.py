"""CPU fixtures for the approved Expand CLI and notebook launch gates."""
from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
import io
import json
import re
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import stage4_expand as expand


def notebook(path, position):
    return "".join(json.loads(path.read_bytes())["cells"][position]["source"])


def matrix(kind):
    slots = expand.SLOTS if kind == "D2-G" else expand.E5
    return dict(kind=kind, e2_budget=430, threshold_pp="0.50", revision="a" * 40,
                checkpoint_sha256=expand.CHECKPOINTS[next(iter(slots))[2]],
                blocks=[dict(slot=slot) for slot in sorted(slots)])


class Stage4ExpandTests(unittest.TestCase):
    def test_coverage_from_locked_table(self):
        a = ([705, 766, 511, 784, 524, 523, 539, 531, 571, 527],
             [549, 542, 665, 630, 564, 520, 566, 915, 597, 433],
             [626, 600, 539, 538, 751, 647, 569, 519, 496, 696])
        for counts, minimum, at_500 in zip(a, (500, 433, 496), (36, 28, 28)):
            self.assertEqual(expand.coverage(counts, 430), (minimum, 36))
            self.assertEqual(expand.coverage(counts, 500), (minimum, at_500))
        self.assertEqual(expand.coverage([500]*9+[429], 430), (429, 28))

    def test_strict_sign_threshold_and_replication(self):
        def rows(values):
            return {seed: dict(Abar=Fraction(a), AT=Fraction(t)) for seed, (a, t) in zip(expand.SEEDS, values)}
        limit = Fraction(1, 2)
        for value, label in (("0.50", "increase"), ("-0.50", "decrease"), ("0", "inconclusive")):
            self.assertEqual(expand.classify(rows([(value, value)]*3), limit)["label"], label)
        cars = rows([("1.4815", "3.16"), ("0.01", "0.01"), ("0.01", "0.01")])
        self.assertEqual(expand.classify(cars, limit, True)["label"], "same direction, below threshold")
        self.assertEqual(expand.classify(cars, limit)["label"], "increase")
        cars.pop(1995)
        self.assertEqual(expand.classify(cars, limit)["label"], "unclassified")
        self.assertEqual(set(expand.summarize(cars)), {"by_seed"})

    @unittest.skipUnless((ROOT / "hinam_log/New/18_12_26/retrogod_cars_4b_s1993.txt").is_file()
                         and (ROOT / "hinam_log/New/18_12_26/retrogod_cifar100_4b_s1993.txt").is_file(),
                         "historical 4B logs are local artifacts")
    def test_forgetting_recomputed_from_both_4b_logs(self):
        for ds in ("cars", "cifar100"):
            log = (ROOT / "hinam_log/New/18_12_26" / f"retrogod_{ds}_4b_s1993.txt").read_text(encoding="utf8")
            log = "\n".join(line for line in log.splitlines() if re.match(r"\d{4}-\d\d-\d\d ", line))
            counts = expand.parse_counts(log)
            all_metrics = expand.measures(counts, "r0")
            m1 = expand.measures(counts, "m1gate")
            delta = expand.difference(m1, all_metrics)
            self.assertEqual(delta["F"], delta["Peak"] - delta["Final_old"])
            self.assertNotEqual(all_metrics["Final_old"], all_metrics["AT"])
            for arm, metric in (("r0", all_metrics), ("m1gate", m1)):
                saved = float(re.search(rf"\[RFORGET\] arm={arm} tasks=9 all_pp=([\d.]+)", log)[1])
                self.assertAlmostEqual(float(metric["F"]), saved, delta=0.01)
            cnn = float(re.search(r"Forgetting \(CNN\): ([\d.]+)", log)[1])
            self.assertAlmostEqual(float(all_metrics["F"]), cnn, delta=0.01)
            with self.assertRaises(ValueError):
                expand.aggregate(matrix("D2-G"), [dict(slot=(ds, 1993, "in1k"), accepted=False)], "a"*64)

    def test_convert_preserves_id_and_rejects_same_class_swap(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            paths = [f"test/{i//2:02}/{i}.jpg" for i in range(20)]
            test = {str(i): dict(path=path, original_class=i//2, sample_id=str(i))
                    for i, path in enumerate(paths)}
            protocol = dict(task_sizes=[1]*10, class_order=list(range(10)))
            np.savez(directory / "samples.npz", ids=np.arange(20), paths=paths, class_order=np.arange(10))
            for t in range(10):
                labels = np.arange(2*t+2)//2
                np.savez(directory / f"stage_{t}.npz", ids=np.arange(len(labels)), labels=labels,
                         **{f"{arm}_{kind}": labels for arm in expand.ARMS for kind in ("head", "prediction")})
            with patch.object(expand, "inventory", return_value={"test": test}):
                result = expand.convert(("cars", 1993, "in1k"), protocol, {}, directory, "r0")
                self.assertEqual(result[0], [dict(sample_id="0", prediction=0), dict(sample_id="1", prediction=0)])
                with np.load(directory / "stage_0.npz") as data:
                    arrays = dict(data.items())
                arrays["ids"] = np.array([1, 0])
                np.savez(directory / "stage_0.npz", **arrays)
                with self.assertRaisesRegex(ValueError, "ordered IDs"):
                    expand.convert(("cars", 1993, "in1k"), protocol, {}, directory, "r0")


    def test_agg_outputs_checkpoint_interaction_and_paired_components(self):
        base = dict(Abar=Fraction(50), AT=Fraction(55), F=Fraction(5), Peak=Fraction(60), Final_old=Fraction(55))
        m1 = dict(Abar=Fraction(51), AT=Fraction(57), F=Fraction(4), Peak=Fraction(61), Final_old=Fraction(57))
        m1_e5 = dict(m1, Abar=Fraction(53), AT=Fraction(58))
        baseline = dict.fromkeys(expand.ARMS, base)
        rows = {("cifar100", seed, backbone): dict(baseline, m1gate=m1 if backbone == "in1k" else m1_e5)
                for seed in expand.SEEDS for backbone in ("in1k", "in21k")}
        report = expand.report(rows, Fraction(1, 2))
        self.assertEqual(report["AGG1"]["mean"], dict(Abar=2, AT=1))
        paired = report["datasets"]["cifar100/in1k"]["comparisons"]["M1-GOD"]["mean"]
        self.assertEqual(paired["F"], paired["Peak"] - paired["Final_old"])
        for contrast in ("M1-B1", "M1-B1-real"):
            self.assertEqual(report["datasets"]["cifar100/in1k"]["comparisons"][contrast]["mean"]["AT"], 2)
        rows.pop(("cifar100", 1995, "in21k"))
        self.assertEqual(set(expand.report(rows, Fraction(1, 2))["AGG1"]), {"by_seed"})

class Stage4ExpandIntegrationTests(unittest.TestCase):
    """Run the real validators and scorer against local, synthetic artifacts."""

    slot = ("cars", 1993, "in1k")

    @classmethod
    def write_json(cls, name, value):
        path = cls.root / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return str(path)

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.checkpoint = cls.root / "fixture.safetensors"
        cls.checkpoint.write_bytes(b"synthetic checkpoint bytes for the CPU integration test")
        cls.checkpoint_sha = expand.sha256(cls.checkpoint)
        # Substitute only the pinned digest. The actual Stage 5 verifier reads
        # and hashes the checkpoint file, and all validator/scorer code runs.
        for patcher in (patch.object(expand.stage5, "CHECKPOINT_SHA256", cls.checkpoint_sha),
                        patch.dict(expand.CHECKPOINTS, in1k=cls.checkpoint_sha)):
            patcher.start()
            cls.addClassCleanup(patcher.stop)

        classes, train_count, test_count, increment, _ = expand.stage5.DATASETS["cars"]
        order = np.random.RandomState(cls.slot[1]).permutation(classes).tolist()
        sizes = [increment] * 9 + [classes - 9 * increment]
        cls.data = dict(dataset="cars", samples=[
            dict(sample_id=f"{split}-{i}", split=split, path=f"{split}/{i % classes:03d}/{i:05d}.jpg",
                 original_class=i % classes, sha256=hashlib.sha256(f"{split}-{i}".encode()).hexdigest())
            for split, count in (("train", train_count), ("test", test_count)) for i in range(count)
        ])
        cls.data_path = cls.write_json("cars.json", cls.data)
        cls.protocol = dict(
            data_sha256=expand.stage5.canonical_data_sha256(cls.data), class_order=order, task_sizes=sizes,
            checkpoint_sha256=cls.checkpoint_sha, eval_split="test",
            test_transform=[dict(op="resize", size=256), dict(op="center_crop", size=224)],
            accuracy_rule=dict(Abar="mean of stage micro-accuracies", AT="final stage micro-accuracy"),
            exemplar_replay=False, test_task_id=False,
        )
        cls.god = matrix("D2-G")
        cls.god.update(source_sha256="b"*64, scorer_sha256="d"*64, shared_protocol=cls.protocol)
        block = next(entry for entry in cls.god["blocks"] if tuple(entry["slot"]) == cls.slot)
        block.update(protocol=cls.protocol, config_sha256="c"*64)
        cls.god_path = cls.write_json("god.json", cls.god)
        cls.god_sha = expand.sha256(cls.god_path)
        cls.final = dict(shared_protocol=cls.protocol, god_manifest_sha256=cls.god_sha,
                         training_augmentation_approved=True, environment_approved=True,
                         scorer_sha256=expand.sha256(expand.stage5.__file__))
        cls.final_path = cls.write_json("final.json", cls.final)

        original = sorted((row for row in cls.data["samples"] if row["split"] == "test"), key=lambda row: row["path"])
        incremental = {label: i for i, label in enumerate(order)}
        ids = np.asarray(sorted(range(test_count), key=lambda i: incremental[original[i]["original_class"]]))
        paths = [original[i]["path"] for i in ids]
        labels = np.asarray([incremental[original[i]["original_class"]] for i in ids])
        cls.dump = cls.root / "predictions"
        cls.dump.mkdir()
        np.savez(cls.dump / "samples.npz", ids=ids, paths=paths, class_order=order)
        bounds = np.cumsum(sizes)
        heads = bounds.searchsorted(labels, side="right")
        stage_counts = []
        cls.log_records = []
        for stage, end in enumerate(bounds):
            n = int(np.count_nonzero(labels < end))
            stage_counts.append(n)
            path = cls.dump / f"stage_{stage}.npz"
            np.savez(path, ids=ids[:n], labels=labels[:n],
                     **{f"{arm}_{kind}": vector[:n] for arm in expand.ARMS
                        for kind, vector in (("head", heads), ("prediction", labels))})
            ids_sha = hashlib.sha256(ids[:n].astype("<i8").tobytes()).hexdigest()
            cls.log_records.append(f"[RPRED] stage={stage} file={path.name} sha256={expand.sha256(path)} ids_sha256={ids_sha}")
            for arm in sorted(expand.ARMS):
                for task in range(stage + 1):
                    count = int(np.count_nonzero(heads[:n] == task))
                    cls.log_records.append(f"[RTASK] stage={stage} arm={arm} true={task} correct={count} routed={count} n={count}")
                    if stage == 9:
                        route = " ".join(str(count if index == task else 0) for index in range(10))
                        cls.log_records.append(f"[RTCM] task={stage} variant={arm} true={task}: {route}")
            for head in range(stage - 1):
                for arm in ("cur", "past"):
                    refit = dict(task=stage, head=head, arm=arm, budget=430, train=387, holdout=43, id_overlap=0)
                    cls.log_records.append("[R4REFIT] " + json.dumps(refit))
        cls.provenance = dict(manifest_sha256=cls.god_sha, config_sha256=block["config_sha256"], dataset="cars",
                              seed=1993, checkpoint_variant="in1k", source_sha256=cls.god["source_sha256"],
                              code_revision=cls.god["revision"], checkpoint_sha256=cls.checkpoint_sha,
                              class_order_sha256=expand.json_sha256(order))
        cls.meta = dict(provenance=cls.provenance, class_order=order, stage4b=dict(budget=430))
        cls.phase = dict(cls.protocol, dataset="cars", seed=1993, method="GOD All", phase="G",
                         reportable=True, stage_eval_counts=stage_counts)
        cls.phase_path = cls.write_json("phase.json", cls.phase)
        cls.predictions = expand.convert(cls.slot, cls.protocol, cls.data, cls.dump, "r0")
        cls.predictions_path = cls.write_json("converted.json", cls.predictions)
        checked = expand.stage5.check_protocol(cls.phase, cls.data, cls.checkpoint)
        cls.original = expand.stage5.score_predictions(checked, cls.predictions)
        cls.rerun = dict(phase=cls.phase_path, data=cls.data_path, checkpoint=str(cls.checkpoint),
                         predictions=cls.predictions_path, original_score=cls.write_json("score.json", cls.original))

    def receipt(self, meta, records=None):
        log = self.root / "accepted.log"
        if records is None:
            records = self.log_records
        log.write_text("[R1META] " + json.dumps(meta) + "\n" + "\n".join(records), encoding="utf-8")
        return dict(slot=self.slot, accepted=True, manifest_sha256=self.god_sha, log=str(log),
                    log_sha256=expand.sha256(log), data=self.data_path, predictions=str(self.dump))

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            expand.main(list(args))
        return json.loads(out.getvalue())

    def compat_row(self, **changes):
        result = expand.compat(self.god, self.final, self.god_sha, [dict(self.rerun, **changes)])
        self.assertTrue(result["shared_protocol_pass"])
        return next(row for row in result["god_slots"] if row["dataset"] == "cars"
                    and row["seed"] == 1993 and row["method"] == "GOD All")

    def test_compat_cli_rescores_converted_predictions_with_real_stage5_scorer(self):
        reruns = self.write_json("reruns.json", [self.rerun])
        result = self.cli("compat", self.god_path, self.god_sha, self.final_path, expand.sha256(self.final_path), reruns)
        row = next(row for row in result["god_slots"] if row["pass_"])
        self.assertEqual((row["dataset"], row["seed"], row["method"], row["rescored"]), ("cars", 1993, "GOD All", True))
        self.assertEqual(self.original["AT"], 100)
        self.assertEqual(sum(row["pass_"] for row in result["god_slots"]), 1)

    def test_compat_rejects_each_rerun_protocol_change_with_manifests_unchanged(self):
        changed = dict(test_transform=list(reversed(self.protocol["test_transform"])), accuracy_rule={"AT": "other"},
                       exemplar_replay=True, test_task_id=True, eval_split="train", class_order=self.protocol["class_order"][::-1],
                       task_sizes=[19] + self.protocol["task_sizes"][1:], checkpoint_sha256="0"*64, data_sha256="0"*64)
        for field, value in changed.items():
            with self.subTest(field=field):
                row = self.compat_row(phase=self.write_json("bad-phase.json", dict(self.phase, **{field: value})))
                self.assertFalse(row["pass_"])
                self.assertEqual(row["reason"], f"run protocol differs: {field}")
        missing = {key: value for key, value in self.phase.items() if key != "test_transform"}
        row = self.compat_row(phase=self.write_json("missing-transform.json", missing))
        self.assertEqual(row["reason"], "run protocol differs: test_transform")
        final = dict(self.final, shared_protocol=dict(self.protocol, test_transform=["other"]))
        with self.assertRaisesRegex(ValueError, "D3-N blocked"):
            expand.compat(self.god, final, self.god_sha, [])

    def test_compat_rejects_changed_inventory_checkpoint_ids_and_counts(self):
        for field, value in (("sample_id", "different"), ("original_class", 1), ("sha256", "f"*64)):
            with self.subTest(field=field):
                replacement = dict(self.data["samples"][0], **{field: value})
                changed_data = dict(self.data, samples=[replacement, *self.data["samples"][1:]])
                self.assertIn("canonical data manifest SHA-256", self.compat_row(
                    data=self.write_json("changed-data.json", changed_data))["reason"])
        bad_checkpoint = self.root / "wrong.safetensors"
        bad_checkpoint.write_bytes(self.checkpoint.read_bytes() + b"changed")
        self.assertEqual(self.compat_row(checkpoint=str(bad_checkpoint))["reason"], "checkpoint SHA-256 mismatch")
        changed_row = dict(self.predictions[0][0], sample_id="unknown")
        changed_predictions = [[changed_row, *self.predictions[0][1:]], *self.predictions[1:]]
        self.assertIn("unexpected or duplicate sample ID", self.compat_row(
            predictions=self.write_json("bad-predictions.json", changed_predictions))["reason"])
        stage = self.original["stages"][0]
        old_score = dict(self.original, stages=[dict(stage, c_t=stage["c_t"] - 1), *self.original["stages"][1:]])
        self.assertEqual(self.compat_row(original_score=self.write_json("bad-score.json", old_score))["reason"],
                         "rescored counts or identities differ")

    def test_aggregate_cli_reads_an_accepted_block_with_real_npz_and_logs(self):
        accepted = self.write_json("accepted.json", [self.receipt(self.meta)])
        output = self.cli("aggregate", self.god_path, self.god_sha, accepted)
        row = output["datasets"]["cars/in1k"]["arms"]["r0"]["by_seed"]["1993"]
        self.assertEqual((row["Abar"], row["AT"], row["F"]), ("100", "100", "0"))

    def test_aggregate_rejects_each_provenance_change_even_with_fresh_log_hash(self):
        for field, value, reason in (
            ("source_sha256", "0"*64, "source hash"), ("code_revision", "0"*40, "revision"),
            ("checkpoint_sha256", "0"*64, "checkpoint hash"), ("class_order_sha256", "0"*64, "class order"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                meta = dict(self.meta, provenance=dict(self.provenance, **{field: value}))
                expand.aggregate(self.god, [self.receipt(meta)], self.god_sha)
        changed = self.protocol["class_order"][::-1]
        for digest in (self.provenance["class_order_sha256"], expand.json_sha256(changed)):
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, "class order"):
                meta = dict(self.meta, class_order=changed, provenance=dict(self.provenance, class_order_sha256=digest))
                expand.aggregate(self.god, [self.receipt(meta)], self.god_sha)

    def test_aggregate_rejects_inconsistent_prediction_counts(self):
        records = self.log_records.copy()
        index = next(i for i, row in enumerate(records) if row.startswith("[RTASK]"))
        records[index] = re.sub(r"correct=\d+", "correct=0", records[index])
        with self.assertRaisesRegex(ValueError, "predictions and RTASK differ"):
            expand.aggregate(self.god, [self.receipt(self.meta, records)], self.god_sha)


@unittest.skipUnless((ROOT / "ipynb/fork-of-god-official.ipynb").is_file(), "the ignored notebook is not present")
class ExpandLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.path = ROOT / "ipynb/fork-of-god-official.ipynb"
        cls.source = notebook(cls.path, 9)
        cls.ns = dict(BASE_EXEC_DIR=str(cls.base))
        with patch("builtins.print"):
            exec(notebook(cls.path, 7), cls.ns)
        cls.configs = cls.base / "exps"
        cls.weight = cls.base / "weights.safetensors"
        with cls.weight.open("wb") as stream:
            stream.truncate(410397786)
        (cls.base / "REVISION").write_text("a"*40)
        (cls.base / "backbone").mkdir()
        (cls.base / "backbone/Lora_vit.py").write_text(
            f'timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)\n'
            f'load_checkpoint(checkpoint_model, "{cls.weight}", strict=False)')
        (cls.base / "utils").mkdir()
        data = cls.base / "data"
        (cls.base / "utils/data.py").write_text("".join(
            f'class {name}(iData):\n    train_dir = "{data.as_posix()}/{ds}/train"\n'
            f'    test_dir = "{data.as_posix()}/{ds}/test"\n' for name, ds in (("CUB", "cub_processed"), ("CARS", "cars"))))
        cls.manifests = {}
        for kind in ("D2-G", "E5"):
            manifest = matrix(kind)
            manifest["source_sha256"] = expand.json_sha256([
                (p.relative_to(cls.base).as_posix(), expand.sha256(p)) for p in sorted(cls.base.rglob("*.py"))])
            for block in manifest["blocks"]:
                cfg = expand.read_json(cls.configs / expand.config_name(tuple(block["slot"])))
                block.update(config_sha256=expand.json_sha256(cfg), protocol=dict(data_sha256="f"*64, class_order=[0]))
            path = cls.base / f"{kind}.json"
            path.write_text(json.dumps(manifest), encoding="utf8")
            cls.manifests[kind] = path, expand.sha256(path), manifest["checkpoint_sha256"]

    def request(self, slot):
        gate = expand.slot_group(slot)
        kind = "E5" if gate == "X5" else "D2-G"
        path, digest, _ = self.manifests[kind]
        record = dict(manifest_sha256=digest, gpu_hours=1, slots=[slot])
        approvals = {gate: dict(record, gate=gate)}
        if gate != "X5":
            approvals["D2-G"] = dict(record, gate="D2-G")
            if slot != expand.ROUTE:
                approvals["route"] = dict(accepted=True, slot=expand.ROUTE, log_sha256="b"*64, manifest_sha256=digest)
        if slot[0] == "cub":
            approvals["S6-CUB"] = dict(approved=True, manifest_sha256=digest)
        return dict(slot=slot, manifest=path, approvals=approvals)

    def perform(self, request, fail=False, **overrides):
        slot = tuple(request["slot"])
        kind = "E5" if slot[2] == "in21k" else "D2-G"
        digest = self.manifests[kind][2]
        actual_hash = expand.sha256
        env = dict(self.ns, CODE_INPUT=str(ROOT / "tools"), DS="omnibenchmark", STAGE="ROUND3_EXPORT",
                   TIER="paper", VIT_VARIANT=slot[2], w=str(self.weight), DATA_DIR=str(self.base / "data"),
                   EXPAND_REQUEST=request, _find_cub_original=lambda: self.base, __name__="__fixture__")
        env.update(overrides)
        # The CUB validator is shared and tested through the historical fixtures. Here use a mock
        # because the approval matrix fixture has no images.
        source = self.source.replace("round3_official_cub(original, root)", "mock_cub(original, root)")
        env["mock_cub"] = MagicMock()
        safe = MagicMock()
        safe.__enter__.return_value.get_slice.return_value.get_shape.return_value = [21843, 768]
        with patch.object(expand, "sha256", side_effect=lambda p: digest if p == self.weight else actual_hash(p)), \
                patch("safetensors.safe_open", return_value=safe), patch("subprocess.check_output", return_value="mock driver"), \
                patch("subprocess.run") as run:
            if fail:
                with self.assertRaises((ValueError, OSError, TypeError)):
                    exec(source, env)
                run.assert_not_called()
            else:
                exec(source, env)
                run.assert_called_once()
                command = run.call_args.args[0]
                self.assertEqual(command[1:3], ["main.py", "--config"])
                self.assertEqual(Path(command[-1]).name, expand.config_name(slot))

    def test_all_slots_launch_once_with_stale_ds_and_stage(self):
        names = {p.name for p in self.configs.glob("*_paper_rg_expand*.json")}
        self.assertEqual(names, {expand.config_name(slot) for slot in expand.SLOTS | expand.E5})
        for slot in sorted(expand.SLOTS | expand.E5):
            with self.subTest(slot=slot):
                self.perform(self.request(slot))
                ds, seed, _ = slot
                cfg = expand.read_json(self.configs / expand.config_name(slot))
                baseline = expand.read_json(self.ns["make_cfg"](ds, "paper", "rg_round1",
                                            self.ns["SCN"]["rg_round1"], seed=seed))
                non_retro = lambda row: {k: v for k, v in row.items()
                                         if not k.startswith("rg_") and k not in {"prefix", "logname"}}
                self.assertEqual(non_retro(cfg), non_retro(baseline))

    def test_missing_wrong_or_partial_launch_permissions(self):
        cases = [
            (expand.ROUTE, "D2-G"), (expand.ROUTE, "X3"),
            (("cars",1993,"in1k"), "XR"), (("imageneta",1994,"in1k"), "D3-G"),
            (("imagenetr",1993,"in1k"), "route"), (("cub",1993,"in1k"), "S6-CUB"),
            (("cifar100",1993,"in21k"), "X5"),
        ]
        for slot, record in cases:
            with self.subTest(slot=slot, record=record):
                request = self.request(slot)
                del request["approvals"][record]
                self.perform(request, fail=True)
        for slot, gate in ((expand.ROUTE, "D2-G"), (expand.ROUTE, "X3"),
                           (("cars",1993,"in1k"), "XR"), (("cifar100",1993,"in21k"), "X5")):
            for key, value in (("manifest_sha256", "0"*64), ("slots", [("cub",1995,"in1k")]), ("gpu_hours", None)):
                with self.subTest(slot=slot, gate=gate, key=key):
                    request = self.request(slot)
                    request["approvals"][gate][key] = value
                    self.perform(request, fail=True)
        self.perform(self.request(expand.ROUTE), fail=True, VIT_VARIANT="in21k")
        self.perform(self.request(expand.ROUTE), fail=True, w=None)
        request = self.request(("cars", 1993, "in1k"))
        request["slot"] = ("cifar100", 1993, "in1k")
        self.perform(request, fail=True)
        revision = self.base / "REVISION"
        try:
            revision.unlink()
            self.perform(self.request(expand.ROUTE), fail=True)
        finally:
            revision.write_text("a"*40)

    def test_archived_round3_export_source_is_exact(self):
        import ast
        backup_dir = ROOT / "backups/ipynb"
        prior = next(p for p in sorted(backup_dir.glob(self.path.name + ".bak_*"), reverse=True)
                     if "def launch_round3_export" in {line.split("(")[0] for line in notebook(p, 9).splitlines()})
        old = notebook(prior, 9)
        archived = self.source.split("prior source).\n", 1)[1].split("\n\n# Shared CUB identity check.", 1)[0]
        self.assertEqual("".join(line[2:] for line in archived.splitlines(keepends=True)),
                         old[old.index("# ===== ROUND3 EXPORT"):])
        self.assertEqual([n.name for n in ast.parse(self.source).body if isinstance(n, ast.FunctionDef)],
                         ["round3_official_cub", "launch_expand"])
