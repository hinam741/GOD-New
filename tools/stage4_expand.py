"""CPU validation and reporting for Stage 4 Expand v5.1.

A locked manifest contains kind (D2-G or E5), e2_budget, threshold_pp (a
decimal string), revision, source_sha256, checkpoint_sha256 and blocks.
Each block contains slot [dataset, seed, backbone], config_sha256 (canonical
JSON), and a protocol with class_order, task_sizes, data_sha256 and the shared
evaluation fields (checkpoint_sha256, eval_split, test_transform,
accuracy_rule, exemplar_replay and test_task_id). For compat, each rerun's
Stage 5 phase JSON repeats every field of its locked block protocol.
Data uses the Stage 5 inventory schema. For CIFAR-100,
supply a separate A4 index-to-test-ID list, pinned by the block protocol.
File digests are SHA-256 of the stored bytes unless explicitly stated.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

try:
    from . import benchmark_stage5_accuracy as stage5
except ImportError:
    import benchmark_stage5_accuracy as stage5

DATASETS = {"cars": "cars", "cifar100": "cifar100", "imageneta": "imagenet-a",
            "imagenetr": "imagenet-r", "cub": "cub"}
SEEDS = stage5.PRIMARY_SEEDS
SLOTS = frozenset((ds, seed, "in1k") for ds in DATASETS for seed in SEEDS)
E5 = frozenset(("cifar100", seed, "in21k") for seed in SEEDS)
ROUTE = ("imageneta", 1993, "in1k")
CHECKPOINTS = {"in1k": stage5.CHECKPOINT_SHA256,
               "in21k": "2d31bb5597c720912f8ea5e4f1de73909a6911798d78ae5d1b9d63a955fed049"}
COMPAT_FIELDS = {
    "class_order", "task_sizes", "data_sha256", "checkpoint_sha256", "eval_split",
    "test_transform", "accuracy_rule", "exemplar_replay", "test_task_id",
}
ARMS = {"r0", "b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate",
        "m1ncgate", "curgate", "pastgate"}
require = stage5.require
read_json = stage5.read_json
json_sha256 = stage5.json_sha256


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned_json(path, digest):
    require(path is not None and stage5.is_sha256(digest), "missing artifact path or SHA-256 pin")
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch: {path}")
    return json.loads(raw)


def slot_group(slot):
    require(slot in SLOTS | E5, f"unknown Expand slot: {slot}")
    ds, seed, backbone = slot
    if backbone == "in21k":
        return "X5"
    if ds in {"cars", "cifar100"}:
        return "XR" if seed == 1993 else "X3"
    return "D3-G" if ds == "cub" or seed != 1993 else "X3"


def config_name(slot):
    ds, seed, backbone = slot
    scenario = "rg_expand_in21k" if backbone == "in21k" else "rg_expand"
    tag = "" if seed == 1993 else f"_s{seed}"
    return f"{ds}_paper_{scenario}_T10{tag}.json"


def manifest_blocks(manifest):
    require(manifest["kind"] in {"D2-G", "E5"}, "unknown manifest kind")
    slots = SLOTS if manifest["kind"] == "D2-G" else E5
    blocks = {tuple(block["slot"]): block for block in manifest["blocks"]}
    require(set(blocks) == slots and len(manifest["blocks"]) == len(slots), "wrong manifest matrix")
    backbone = next(iter(slots))[2]
    require(manifest["e2_budget"] == 430 and manifest["checkpoint_sha256"] == CHECKPOINTS[backbone],
            "wrong locked E2 budget or checkpoint")
    threshold(manifest)
    return blocks


def threshold(manifest):
    require(isinstance(manifest["threshold_pp"], str), "threshold must be a decimal string")
    value = Fraction(manifest["threshold_pp"])
    require(value > 0, "threshold must be positive")
    return value


def authorize(slot, approvals, manifest_path):
    gate = slot_group(slot)
    manifest_gate = "X5" if gate == "X5" else "D2-G"
    record = approvals.get(gate, {})
    pin = approvals.get(manifest_gate, {}).get("manifest_sha256")
    manifest = pinned_json(manifest_path, pin)
    require(manifest["kind"] == ("E5" if gate == "X5" else "D2-G"), "wrong approval manifest kind")
    block = manifest_blocks(manifest)[slot]
    for key in {gate, manifest_gate}:
        approval = approvals.get(key, {})
        named = [tuple(row) for row in approval.get("slots", [])]
        hours = approval.get("gpu_hours")
        allowed = E5 if key == "X5" else SLOTS if key == "D2-G" else {
            cell for cell in SLOTS if slot_group(cell) == key}
        require(approval.get("gate") == key and approval.get("manifest_sha256") == pin
                and slot in named and set(named) <= allowed and len(named) == len(set(named))
                and type(hours) in (float, int) and 0 < hours < float("inf"), f"missing or invalid {key} approval")
    if gate != "X5" and slot != ROUTE:
        route = approvals.get("route", {})
        require(route.get("accepted") is True and tuple(route.get("slot", ())) == ROUTE
                and route.get("manifest_sha256") == pin and stage5.is_sha256(route.get("log_sha256")),
                "missing accepted route-check record")
    if slot[0] == "cub":
        decision = approvals.get("S6-CUB", {})
        require(decision.get("approved") is True and decision.get("manifest_sha256") == pin,
                "missing S6-CUB decision")
    return manifest, block


def validate_config(slot, cfg, block):
    name = Path(config_name(slot)).stem
    prefix = "rg_expand_in21k" if slot in E5 else "rg_expand"
    dataset = "cifar224" if slot[0] == "cifar100" else slot[0]
    require(cfg["dataset"] == dataset and cfg["logname"] == name and cfg["prefix"] == prefix and cfg["seed"] == [slot[1]]
            and cfg.get("rg_e2_budget") == 430 and cfg.get("rg_stage4b") == "e1e2"
            and cfg.get("retro") is True and cfg.get("rg_round1") is True
            and cfg.get("rg_bank_per_task") == 500 and cfg.get("rg_ood_bank") is True
            and not any(cfg.get(key) for key in ("rg_score_only", "rg_round3", "rg_stage4c"))
            and set(cfg["rg_variants"]) == ARMS - {"r0"} and bool(cfg.get("rg_dump_dir"))
            and json_sha256(cfg) == block["config_sha256"], f"invalid or unpinned config: {name}")


def coverage(counts, budget):
    bank = [min(500, count) for count in counts]
    pairs = 0
    capacities = []
    for stage in range(2, len(bank)):
        for head in range(stage - 1):
            past = bank[head + 1:stage]
            capacities.append(min(bank[stage], sum(past)))
            q, remainder = divmod(budget, len(past))
            if bank[stage] >= budget and all(n >= q + (i >= len(past) - remainder)
                                              for i, n in enumerate(past)):
                pairs += 1
    return min(capacities), pairs


def inventory(slot, protocol, data):
    ds, seed, backbone = slot
    canonical = DATASETS[ds]
    classes, train, test, inc, seeds = stage5.DATASETS[canonical]
    splits = stage5.validate_data(data, canonical, classes, train, test, True)
    require(protocol["data_sha256"] == stage5.canonical_data_sha256(data), "inventory hash mismatch")
    order = protocol["class_order"]
    sizes = [inc] * 9 + [classes - 9 * inc]
    require(protocol["task_sizes"] == sizes and sorted(order) == list(range(classes))
            and json_sha256(order) == stage5.CLASS_ORDER_SHA256[classes][seeds.index(seed)],
            "class order or task sizes differ from locked pins")
    require(protocol["eval_split"] == "test" and protocol["checkpoint_sha256"] == CHECKPOINTS[backbone],
            "wrong split or checkpoint")
    return splits


def check(manifest, config_dir, data_dir):
    results = []
    inventories = {}
    for slot, block in sorted(manifest_blocks(manifest).items()):
        cfg = read_json(Path(config_dir) / config_name(slot))
        validate_config(slot, cfg, block)
        ds = DATASETS[slot[0]]
        if ds not in inventories:
            inventories[ds] = read_json(Path(data_dir) / f"{ds}.json")
        splits = inventory(slot, block["protocol"], inventories[ds])
        sizes = block["protocol"]["task_sizes"]
        require(cfg["init_cls"] == cfg["increment"] == sizes[0]
                and cfg["num_classes"] == sum(sizes), "config class partition differs from manifest")
        counts = Counter(row["original_class"] for row in splits["train"].values())
        order = block["protocol"]["class_order"]
        ends = np.cumsum([0, *sizes])
        tasks = [sum(counts[label] for label in order[a:b]) for a, b in zip(ends, ends[1:])]
        minimum, pairs = coverage(tasks, 430)
        require(minimum >= 430 and pairs == 36, f"{slot}: A4 cannot supply all 36 pairs at 430")
        results.append(dict(slot=slot, minimum=minimum, pairs=pairs, pairs_at_500=coverage(tasks, 500)[1]))
    return results


def load_predictions(slot, protocol, data, directory, cifar_ids=None):
    splits = inventory(slot, protocol, data)
    test = splits["test"]
    directory = Path(directory)
    with np.load(directory / "samples.npz", allow_pickle=False) as samples:
        ids, paths, order = (samples[k].tolist() for k in ("ids", "paths", "class_order"))
    require(order == protocol["class_order"] and len(paths) == len(ids) == len(test)
            and all(type(i) is int for i in ids) and sorted(ids) == list(range(len(ids))),
            "invalid final identities or class order")
    if slot[0] == "cifar100":
        require(isinstance(cifar_ids, list) and len(cifar_ids) == len(test)
                and set(cifar_ids) == set(test) and json_sha256(cifar_ids) == protocol["cifar_test_ids_sha256"],
                "CIFAR requires the pinned A4 original-index map")
        joined = [test[cifar_ids[i]] for i in ids]
    else:
        by_path = {row["path"]: row for row in test.values()}
        require(len(set(paths)) == len(paths) and set(paths) == set(by_path), "A4 test path join differs")
        require([by_path[path]["path"] for path in sorted(paths)] ==
                [path for _, path in sorted(zip(ids, paths))], "test paths differ from original ImageFolder index order")
        joined = [by_path[path] for path in paths]
    labels = np.asarray([order.index(row["original_class"]) for row in joined])
    require(list(zip(labels.tolist(), ids)) == sorted(zip(labels.tolist(), ids)),
            "final ordered IDs differ from the class-grouped original test order")
    stage_arrays = []
    for stage, end in enumerate(np.cumsum(protocol["task_sizes"])):
        n = int(np.count_nonzero(labels < end))
        path = directory / f"stage_{stage}.npz"
        with np.load(path, allow_pickle=False) as raw:
            require(set(raw.files) == {"ids", "labels"} | {
                f"{arm}_{key}" for arm in ARMS for key in ("head", "prediction")}, "invalid prediction fields")
            arrays = dict(raw.items())
        require(all(a.dtype.kind in "iu" and a.shape == (n,) for a in arrays.values())
                and np.array_equal(arrays["ids"], ids[:n])
                and np.array_equal(arrays["labels"], labels[:n]), f"stage {stage}: ordered IDs or labels differ")
        bounds = np.cumsum(protocol["task_sizes"])
        for arm in ARMS:
            head, pred = (arrays[f"{arm}_{k}"] for k in ("head", "prediction"))
            require(np.all((0 <= pred) & (pred < end)) and np.array_equal(head, bounds.searchsorted(pred, side="right")),
                    f"stage {stage}: invalid selected head or predicted label for {arm}")
        stage_arrays.append(arrays)
    return joined, stage_arrays


def convert(slot, protocol, data, directory, arm, cifar_ids=None):
    require(arm in ARMS, "unknown prediction arm")
    joined, arrays = load_predictions(slot, protocol, data, directory, cifar_ids)
    order = protocol["class_order"]
    return [[dict(sample_id=row["sample_id"], prediction=order[pred])
             for row, pred in zip(joined, stage[f"{arm}_prediction"])] for stage in arrays]


def parse_counts(log):
    counts = {}
    for stage, arm, task, correct, routed, n in re.findall(
            r"\[RTASK\] stage=(\d+) arm=(\w+) true=(\d+) correct=(\d+) routed=(\d+) n=(\d+)", log):
        key = arm, int(stage), int(task)
        c, r, n = int(correct), int(routed), int(n)
        require(key not in counts and 0 <= c <= r <= n and n > 0, "invalid or duplicate RTASK")
        counts[key] = c, r, n
    require(len(counts) == log.count("[RTASK]"), "malformed RTASK")
    return counts


def verify_prediction_counts(log, protocol, arrays, directory):
    counts = parse_counts(log)
    bounds = np.cumsum(protocol["task_sizes"])
    matrices = {}
    expected_counts = {}
    records = re.findall(r"\[RPRED\] stage=(\d+) file=(stage_\d+\.npz) sha256=([a-f0-9]{64}) ids_sha256=([a-f0-9]{64})", log)
    require(len(records) == log.count("[RPRED]") == len(arrays), "missing or malformed RPRED")
    for stage, (a, record) in enumerate(zip(arrays, records)):
        name = f"stage_{stage}.npz"
        ids_sha = hashlib.sha256(a["ids"].astype("<i8", copy=False).tobytes()).hexdigest()
        require(record == (str(stage), name, sha256(Path(directory) / name), ids_sha), "RPRED digest mismatch")
        tasks = bounds.searchsorted(a["labels"], side="right")
        for arm in ARMS:
            head, pred = a[f"{arm}_head"], a[f"{arm}_prediction"]
            for task in range(stage + 1):
                mask = tasks == task
                key = arm, stage, task
                row = np.bincount(head[mask].astype(int), minlength=stage + 1).tolist()
                matrices[key] = row
                expected_counts[key] = int(np.count_nonzero(pred[mask] == a["labels"][mask])), row[task], sum(row)
    require(counts == expected_counts, "predictions and RTASK differ")
    seen = set()
    for stage, arm, task, row in re.findall(r"\[RTCM\] task=(\d+) variant=(\w+) true=(\d+): ([0-9 ]+)", log):
        key = arm, int(stage), int(task)
        require(key not in seen and matrices.get(key) == list(map(int, row.split())), "predictions and RTCM differ")
        seen.add(key)
    require(len(seen) == log.count("[RTCM]") and all((arm, 9, task) in seen for arm in ARMS for task in range(10)),
            "missing or malformed RTCM")
    return counts


def measures(counts, arm):
    stages = []
    per_task = {}
    for stage in range(10):
        rows = [counts[arm, stage, task] for task in range(stage + 1)]
        stages.append(Fraction(100 * sum(c for c, _, _ in rows), sum(n for _, _, n in rows)))
        for task, (c, _, n) in enumerate(rows):
            require(n == counts[arm, 9, task][2], "task denominator differs across stages")
            per_task[stage, task] = Fraction(100 * c, n)
    peak = statistics.mean(max(per_task[s, t] for s in range(t, 10)) for t in range(9))
    final_old = statistics.mean(per_task[9, t] for t in range(9))
    return dict(Abar=statistics.mean(stages), AT=stages[-1], F=peak-final_old, Peak=peak, Final_old=final_old)


def difference(left, right):
    return {k: left[k] - right[k] for k in left}


def summarize(rows):
    result = {"by_seed": rows}
    if set(rows) == set(SEEDS):
        result["mean"] = {key: statistics.mean(row[key] for row in rows.values()) for key in rows[SEEDS[0]]}
        result["sample_sd"] = {key: statistics.stdev(row[key] for row in rows.values()) for key in rows[SEEDS[0]]}
    return result


def classify(rows, limit, replication=False):
    if set(rows) != set(SEEDS):
        return dict(label="unclassified", missing=sorted(set(SEEDS) - rows.keys()))
    keys = ("Abar", "AT")
    values = [rows[seed][key] for seed in SEEDS for key in keys]
    sign = 1 if all(v > 0 for v in values) else -1 if all(v < 0 for v in values) else 0
    if not sign:
        return dict(label="inconclusive", signs={seed: {key: (rows[seed][key] > 0) - (rows[seed][key] < 0)
                                                        for key in keys} for seed in SEEDS})
    windows = [SEEDS, SEEDS[1:]] if replication else [SEEDS]
    below = [[key for key in keys if sign * statistics.mean(rows[seed][key] for seed in seeds) < limit]
             for seeds in windows]
    return dict(label="same direction, below threshold" if any(below) else "increase" if sign == 1 else "decrease",
                below_threshold=below)


def routing_changes(protocol, arrays):
    bounds = np.cumsum(protocol["task_sizes"])
    result = Counter()
    for stage, a in enumerate(arrays):
        tasks = bounds.searchsorted(a["labels"], side="right")
        before, after = a["m1ncgate_head"], a["m1gate_head"]
        correct_before = a["m1ncgate_prediction"] == a["labels"]
        correct_after = a["m1gate_prediction"] == a["labels"]
        for i in np.flatnonzero(before != after):
            key = stage, int(tasks[i]), int(before[i]), int(after[i]), bool(correct_before[i]), bool(correct_after[i])
            result[key] += 1
    return [dict(stage=s, true=t, from_head=a, to_head=b, from_correct=x, to_correct=y, n=n)
            for (s, t, a, b, x, y), n in sorted(result.items())]


def aggregate(manifest, accepted, manifest_digest, diagnostics=None):
    blocks = manifest_blocks(manifest)
    rows = {}
    for run in accepted:
        slot = tuple(run["slot"])
        require(slot in blocks and slot not in rows and run["accepted"] is True
                and run["manifest_sha256"] == manifest_digest, "unaccepted, duplicate or out-of-scope block")
        block = blocks[slot]
        log_path, directory = run["log"], run["predictions"]
        require(stage5.is_sha256(run["log_sha256"]) and sha256(log_path) == run["log_sha256"], "accepted log hash differs")
        log = Path(log_path).read_text(encoding="utf-8")
        meta, = [json.loads(s) for s in re.findall(r"\[R1META\] (\{[^\n]+\})", log)]
        prov = meta["provenance"]
        require(prov["manifest_sha256"] == manifest_digest and prov["config_sha256"] == block["config_sha256"]
                and prov["dataset"] == slot[0] and prov["seed"] == slot[1]
                and prov["checkpoint_variant"] == slot[2] and meta["stage4b"]["budget"] == 430,
                "log is not from the accepted Expand slot")
        protocol = block["protocol"]
        require(stage5.is_sha256(manifest.get("source_sha256"))
                and prov.get("source_sha256") == manifest["source_sha256"],
                "logged source hash differs from the locked manifest")
        revision = manifest.get("revision")
        require(isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{40}", revision)
                and prov.get("code_revision") == revision,
                "logged revision differs from the locked manifest")
        require(prov.get("checkpoint_sha256") == manifest["checkpoint_sha256"] == protocol["checkpoint_sha256"],
                "logged checkpoint hash differs from the locked manifest")
        order = protocol["class_order"]
        require(json_sha256(meta.get("class_order")) == json_sha256(order)
                and prov.get("class_order_sha256") == json_sha256(order),
                "logged class order or its digest differs from the locked slot")
        _, arrays = load_predictions(slot, protocol, read_json(run["data"]), directory,
                                     read_json(run["cifar_ids"]) if slot[0] == "cifar100" else None)
        counts = verify_prediction_counts(log, protocol, arrays, directory)
        refits = [json.loads(raw) for raw in re.findall(r"\[R4REFIT\] (\{[^\n]+\})", log)]
        comparable = {(stage, head, arm) for stage in range(2, 10)
                      for head in range(stage - 1) for arm in ("cur", "past")}
        require(len(refits) == log.count("[R4REFIT]") == len(comparable)
                and {(r["task"], r["head"], r["arm"]) for r in refits} == comparable
                and all((r["budget"], r["train"], r["holdout"], r["id_overlap"]) == (430, 387, 43, 0)
                        for r in refits), "Expand log lacks the locked 36 matched pairs")
        for stage in range(10):
            require(all(counts[arm, stage, stage] == counts["r0", stage, stage] for arm in ARMS),
                    "newest-task invariance failed")
        if diagnostics is not None and slot[0] in {"cars", "cifar100"} and slot[2] == "in1k":
            diagnostics[slot] = routing_changes(protocol, arrays)
        rows[slot] = {arm: measures(counts, arm) for arm in sorted(ARMS)}
    return rows


def report(rows, limit):
    result = {}
    for ds in DATASETS:
        for backbone in ("in1k", "in21k") if ds == "cifar100" else ("in1k",):
            group = {seed: rows[ds, seed, backbone] for seed in SEEDS if (ds, seed, backbone) in rows}
            arms = {arm: summarize({seed: metrics[arm] for seed, metrics in group.items()})
                    for arm in sorted(ARMS)}
            comparisons = {}
            for name, left, right in (
                    ("E1", "m1gate", "m1ncgate"), ("E2", "curgate", "pastgate"),
                    ("A-ID", "m1gate", "m1idgate"), ("A-SYN", "m1gate", "m1synthgate"),
                    ("M1-GOD" if backbone == "in1k" else "E5", "m1gate", "r0"),
                    ("M1-B1", "m1gate", "b1gate"), ("M1-B1-real", "m1gate", "b1realgate")):
                if backbone == "in21k" and name != "E5":
                    continue
                by_seed = {seed: difference(metrics[left], metrics[right]) for seed, metrics in group.items()}
                summary = summarize(by_seed)
                if name in {"E1", "E2", "E5", "A-ID", "A-SYN", "M1-GOD"}:
                    verdict = classify(by_seed, limit if name in {"E1", "E2", "E5"} else Fraction(1, 2),
                                       name in {"E1", "E2"} and ds in {"cars", "cifar100"})
                    if name in {"A-ID", "A-SYN"} and verdict["label"] not in {"increase", "decrease", "unclassified"}:
                        verdict = dict(label="criterion not met")
                    if name == "M1-GOD" and verdict["label"] != "unclassified":
                        means = summary["mean"]
                        mixed = means["Abar"] * means["AT"] < 0 or any(
                            any(row[k] > 0 for row in by_seed.values()) and any(row[k] < 0 for row in by_seed.values())
                            for k in ("Abar", "AT"))
                        verdict = dict(label={"increase": "consistently higher", "decrease": "consistently lower"}.get(
                            verdict["label"], "mixed" if mixed else "close"))
                    summary["verdict"] = verdict
                comparisons[name] = summary
            result[f"{ds}/{backbone}"] = dict(arms=arms, comparisons=comparisons)
    checkpoint = {}
    for seed in SEEDS:
        if all(("cifar100", seed, backbone) in rows for backbone in ("in1k", "in21k")):
            a, b = (rows["cifar100", seed, backbone] for backbone in ("in21k", "in1k"))
            checkpoint[seed] = {k: (a["m1gate"][k] - a["r0"][k]) - (b["m1gate"][k] - b["r0"][k])
                                for k in ("Abar", "AT")}
    return dict(datasets=result, AGG1=summarize(checkpoint))


def compat(god, final, god_digest, reruns):
    require(final["god_manifest_sha256"] == god_digest and god["shared_protocol"]
            and god["shared_protocol"] == final["shared_protocol"],
            "shared protocol differs; D3-N blocked")
    require(final.get("training_augmentation_approved") is True and final.get("environment_approved") is True,
            "training augmentation or environment approval missing; D3-N blocked")
    script_digest = sha256(Path(stage5.__file__))
    require(final["scorer_sha256"] == script_digest, "run compat with the final Stage 5 scorer")
    blocks = manifest_blocks(god)
    require(god["kind"] == "D2-G", "compat requires the D2-G manifest")
    dataset_keys = {canonical: ds for ds, canonical in DATASETS.items()}
    verdicts = {}
    for run in reruns:
        phase = read_json(run["phase"])
        key = phase["dataset"], phase["seed"], phase["method"]
        require(key not in verdicts and phase["method"] in stage5.GOD_METHODS, "duplicate or non-GOD compat rerun")
        try:
            slot = dataset_keys[phase["dataset"]], phase["seed"], "in1k"
            locked = blocks[slot]["protocol"]
            require(isinstance(locked, dict) and COMPAT_FIELDS <= locked.keys()
                    and locked["eval_split"] == "test" and bool(locked["test_transform"])
                    and bool(locked["accuracy_rule"]) and locked["exemplar_replay"] is False
                    and locked["test_task_id"] is False, "incomplete or invalid locked run protocol")
            for field, expected in sorted(locked.items()):
                require(field in phase and json_sha256(phase[field]) == json_sha256(expected),
                        f"run protocol differs: {field}")
            protocol = stage5.check_protocol(phase, read_json(run["data"]), run["checkpoint"])
            scored = stage5.score_predictions(protocol, read_json(run["predictions"]))
            original = read_json(run["original_score"])
            signature = lambda score: [(s["c_t"], s["n_t"], sorted(
                (p["sample_id"], p["original_class"]) for p in s["predictions"])) for s in score["stages"]]
            require(signature(scored) == signature(original), "rescored counts or identities differ")
            verdicts[key] = dict(pass_=True, rescored=god["scorer_sha256"] != script_digest)
        except (ValueError, KeyError, OSError) as error:
            verdicts[key] = dict(pass_=False, reason=str(error))
    return dict(shared_protocol_pass=True, god_slots=[dict(dataset=DATASETS[ds], seed=seed, method=method, **verdicts.get(
        (DATASETS[ds], seed, method), dict(pass_=False, reason="missing accepted predictions for rescoring")))
        for ds, seed, _ in sorted(SLOTS) for method in stage5.GOD_METHODS])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "convert", "aggregate", "compat"):
        command = commands.add_parser(name)
        command.add_argument("manifest", type=Path)
        command.add_argument("manifest_sha256")
        if name == "check":
            command.add_argument("config_dir", type=Path)
            command.add_argument("data_dir", type=Path)
        elif name == "convert":
            command.add_argument("dataset")
            command.add_argument("seed", type=int)
            command.add_argument("backbone")
            command.add_argument("data", type=Path)
            command.add_argument("directory", type=Path)
            command.add_argument("arm")
            command.add_argument("--cifar-ids", type=Path)
        elif name == "aggregate":
            command.add_argument("accepted", type=Path)
            command.add_argument("--e5-manifest", type=Path)
            command.add_argument("--e5-sha256")
        else:
            command.add_argument("final", type=Path)
            command.add_argument("final_sha256")
            command.add_argument("reruns", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = pinned_json(args.manifest, args.manifest_sha256)
        if args.command == "check":
            output = check(manifest, args.config_dir, args.data_dir)
        elif args.command == "convert":
            slot = args.dataset, args.seed, args.backbone
            protocol = manifest_blocks(manifest)[slot]["protocol"]
            output = convert(slot, protocol, read_json(args.data), args.directory, args.arm,
                             read_json(args.cifar_ids) if args.cifar_ids else None)
        elif args.command == "aggregate":
            accepted = read_json(args.accepted)
            e5 = [run for run in accepted if tuple(run["slot"]) in E5]
            require(manifest["kind"] == "D2-G", "aggregate requires D2-G as the primary manifest")
            diagnostics = {}
            rows = aggregate(manifest, [run for run in accepted if run not in e5], args.manifest_sha256, diagnostics)
            if e5 or args.e5_manifest or args.e5_sha256:
                e5_manifest = pinned_json(args.e5_manifest, args.e5_sha256)
                require(e5_manifest["kind"] == "E5" and threshold(e5_manifest) == threshold(manifest),
                        "E5 manifest differs from locked rules")
                rows.update(aggregate(e5_manifest, e5, args.e5_sha256))
            output = report(rows, threshold(manifest))
            cifar_e1 = output["datasets"]["cifar100/in1k"]["comparisons"]["E1"]["by_seed"]
            if all(seed in cifar_e1 and all(cifar_e1[seed][k] < 0 for k in ("Abar", "AT")) for seed in SEEDS[1:]):
                output["E1_routing_changes"] = [dict(slot=slot, previously_seen=slot[1] == 1993, changes=changes)
                                                for slot, changes in sorted(diagnostics.items())]
        else:
            final = pinned_json(args.final, args.final_sha256)
            output = compat(manifest, final, args.manifest_sha256, read_json(args.reruns))
        print(json.dumps(output, indent=2, default=str, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
