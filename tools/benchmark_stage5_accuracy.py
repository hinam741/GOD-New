"""Stage 5 in1k T10 manifest guard and CPU prediction scorer.

Use `check PHASE DATA CHECKPOINT` to verify inputs, `score PHASE DATA
CHECKPOINT PREDICTIONS` to emit one JSON score row, and `aggregate SCORE ...`
to summarize completed three-seed comparisons. All output is JSON on stdout.

DATA is a JSON object with dataset (one of DATASETS) and samples (an array
of objects with sample_id, split, path, original_class, sha256). IDs are
opaque stable strings, paths are relative POSIX paths (CIFAR records may
share a container path), and original_class is a zero-based original label.
Supply the trusted canonical inventory with its precomputed content hashes.
This tool validates inventory metadata and agreement; it never opens the
sample paths or verifies image bytes. S/V DATA contains only canonical train
records. G/G+/E1/E2 DATA contains both full canonical splits.

PHASE is a per-run JSON object with phase, method, dataset, seed, eval_split,
reportable, checkpoint_sha256, data_sha256, class_order, task_sizes and
stage_eval_counts. Use canonical_data_sha256(DATA) for data_sha256. class_order
lists original labels in incremental order, task_sizes gives new class
counts, and stage_eval_counts gives cumulative evaluation sample counts.
S/V also requires validation_seed=2026 and explicit train_fit_ids and
validation_ids that partition canonical train. For a class with n train
samples, validation requires min(n - 1, max(1, (n + 2) // 5)) samples:
20% rounded to the nearest integer and capped to leave both sides nonempty.
validation_seed records the seed used upstream to select those IDs. The
guard checks the supplied partition and seed; it does not generate IDs.
The run seed selects the class order independently of validation_seed.
Other phase metadata such as config and provenance is bound by
phase_manifest_sha256 in the output.

PREDICTIONS is a JSON array of ten stage arrays in task order. Each stage
contains one {sample_id, prediction} object per expected cumulative sample,
with prediction in original label space. Output preserves the scored
sample_id, original_class and prediction for every stage. Accuracies are
percentages and paired deltas are percentage points. Aggregation accepts
completed comparisons with M1-gate and at least one comparator per dataset.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics


CHECKPOINT_SHA256 = "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"
PRIMARY_SEEDS = (1993, 1994, 1995)
CUB_SEEDS = (1996, 1997, 1998)
DATASETS = {
    # Classes, train count, test count, classes per task, reporting seeds.
    "cifar100": (100, 50000, 10000, 10, PRIMARY_SEEDS),
    "imagenet-a": (200, 5981, 1519, 20, PRIMARY_SEEDS),
    "imagenet-r": (200, 24000, 6000, 20, PRIMARY_SEEDS),
    "cars": (196, 8144, 8041, 20, PRIMARY_SEEDS),
    "cub": (200, 5994, 5794, 20, CUB_SEEDS),
}
CLASS_ORDER_SHA256 = {
    100: (
        "e90204efdce7db6c81fe327d587eb2aab3c34d1088c288eb749cc38d08272d47",
        "bfad3d7869fe31d84ea533e0fab11947311b82d92fef2b5e9456209651c2ce93",
        "d87fa6991cadc5a1040ac27e0a905f7f07a73f8861f7aac35d423a25cead298c",
    ),
    196: (
        "7e078ddfbad62090c089973824360b06b7984ba4645016850aad91e5851d20d1",
        "6a201ed8072320815b8124618bdd9b503407644c83c48d953f564566e692ecd5",
        "898380875fa3dd4f7370b907115ba96e18432efdbf111f3ca3e7d25d6908e6cc",
    ),
    200: (
        "b113214bc61598d0222cbbd0c73ed7dadd552323c679c75f13b7759209671bef",
        "e0ebd4f8ae07f69fa2293de6f38b38ab53613118f030108e5790886f30304ad2",
        "17c035682c597c18c065b9222a3d20159bcfc352b549e58a4f0564d3f4d5567e",
    ),
    "cub": (
        "b77bf0a4f62ad1f702af785757808cfca6b6e3178c15fd2648b23a29d2b2355e",
        "13dc3dca0722ecd0c08fa773394ca99b0854a5f59b29d169a4cdd9035bb498ff",
        "942ad617a285ea635206470ddf0e688c46d327669534ad8104a5c7c5b95db00d",
    ),
}
EXTERNAL_METHODS = ("SD-LoRA", "LoRA-DRS", "EASE")
GOD_METHODS = ("GOD All", "M1-gate")
METHODS = (*GOD_METHODS, *EXTERNAL_METHODS)
SELECTION_PHASES = ("S", "V")
REPORTING_PHASES = ("G", "G+", "E1", "E2")
SAMPLE_FIELDS = {"sample_id", "split", "path", "original_class", "sha256"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_token(value):
    return isinstance(value, str) and bool(value) and value == value.strip() and value.isprintable()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_checkpoint(path):
    """Verify the entire local checkpoint against the single approved digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as checkpoint:
        for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == CHECKPOINT_SHA256, "checkpoint SHA-256 mismatch")
    return CHECKPOINT_SHA256


def canonical_data_sha256(data):
    """Hash DATA with samples sorted by sample_id and JSON keys sorted."""
    return json_sha256({
        "dataset": data["dataset"],
        "samples": sorted(data["samples"], key=lambda row: row["sample_id"]),
    })


def run_spec(run):
    dataset, seed, phase, method = (run.get(key) for key in ("dataset", "seed", "phase", "method"))
    require(isinstance(dataset, str) and dataset in DATASETS, "unknown dataset")
    classes, train_count, test_count, increment, seeds = DATASETS[dataset]
    require(type(seed) is int and seed in seeds, f"invalid seed for {dataset}")
    require(phase in (*SELECTION_PHASES, *REPORTING_PHASES), "unknown phase")
    require(method in METHODS, "unknown method")
    reportable = phase in REPORTING_PHASES
    require(run.get("reportable") is reportable, "reportable flag conflicts with phase")
    require(run.get("eval_split") == ("test" if reportable else "validation"),
            "eval_split conflicts with phase")
    if phase in ("E1", "E2"):
        require(method in EXTERNAL_METHODS and (dataset == "cub") == (phase == "E2"),
                "external reporting phase conflicts with dataset or method")
    if phase in ("G", "G+"):
        require(method in GOD_METHODS, "GOD reporting phase conflicts with method")
    require(run.get("checkpoint_sha256") == CHECKPOINT_SHA256, "wrong checkpoint manifest pin")
    sizes = [increment] * 9 + [classes - 9 * increment]
    given_sizes = run.get("task_sizes")
    require(given_sizes == sizes and all(type(size) is int for size in given_sizes),
            "task sizes do not match the dataset")
    order_pin = CLASS_ORDER_SHA256["cub" if dataset == "cub" else classes][seeds.index(seed)]
    order = run.get("class_order")
    require(isinstance(order, list) and all(type(label) is int for label in order)
            and sorted(order) == list(range(classes)) and json_sha256(order) == order_pin,
            "class order differs from the dataset/seed pin")
    return classes, train_count, test_count, sizes, order_pin


def validate_data(data, dataset, classes, train_count, test_count, reportable):
    require(isinstance(data, dict) and set(data) == {"dataset", "samples"}
            and data["dataset"] == dataset and isinstance(data["samples"], list),
            "invalid canonical data manifest or dataset mismatch")
    splits = {"train": {}}
    if reportable:
        splits["test"] = {}
    seen_ids = set()
    seen_paths = set()
    for row in data["samples"]:
        require(isinstance(row, dict) and set(row) == SAMPLE_FIELDS, "invalid canonical sample fields")
        sample_id, split, path, label, sha = (row[key] for key in (
            "sample_id", "split", "path", "original_class", "sha256"))
        require(isinstance(split, str) and split in splits, "sample split conflicts with phase")
        require(is_token(sample_id) and sample_id not in seen_ids, "invalid or duplicate sample ID")
        require(is_token(path) and "\\" not in path and ":" not in path
                and all(part not in ("", ".", "..") for part in path.split("/")),
                f"invalid relative sample path for {sample_id}")
        require(dataset == "cifar100" or path not in seen_paths, f"duplicate sample path: {path}")
        require(type(label) is int and 0 <= label < classes, f"invalid original class for {sample_id}")
        require(is_sha256(sha), f"invalid content SHA-256 for {sample_id}")
        seen_ids.add(sample_id)
        seen_paths.add(path)
        splits[split][sample_id] = row
    for split, rows in splits.items():
        require(len(rows) == (train_count if split == "train" else test_count),
                f"incorrect {split} sample count")
        require(len({row["original_class"] for row in rows.values()}) == classes,
                f"incomplete class coverage in {split}")
    return splits


def selection_ids(phase, train, classes):
    require(type(phase.get("validation_seed")) is int and phase["validation_seed"] == 2026,
            "S/V requires validation seed 2026")
    partitions = []
    for key in ("train_fit_ids", "validation_ids"):
        ids = phase.get(key)
        require(isinstance(ids, list) and all(is_token(sample_id) for sample_id in ids),
                f"invalid {key}")
        unique = set(ids)
        require(len(unique) == len(ids) and unique <= train.keys(), f"duplicate or non-train ID in {key}")
        require(len({train[sample_id]["original_class"] for sample_id in ids}) == classes,
                f"incomplete class coverage in {key}")
        partitions.append(unique)
    fit, validation = partitions
    require(fit.isdisjoint(validation) and fit | validation == train.keys(),
            "train-fit and validation must form a disjoint partition of canonical train")
    train_counts = Counter(row["original_class"] for row in train.values())
    validation_counts = Counter(train[sample_id]["original_class"] for sample_id in validation)
    for label, count in sorted(train_counts.items()):
        quota = min(count - 1, max(1, (count + 2) // 5))
        require(validation_counts[label] == quota,
                f"class {label}: stratified validation quota is {quota} of {count}, "
                f"got {validation_counts[label]}")
    return validation, json_sha256(sorted(fit)), json_sha256(sorted(validation))


def check_protocol(phase, data, checkpoint):
    """Return checked run metadata and the cumulative ID-to-label maps for scoring."""
    require(isinstance(phase, dict), "phase manifest must be an object")
    classes, train_count, test_count, sizes, order_pin = run_spec(phase)
    order = phase["class_order"]
    reportable = phase["reportable"]
    splits = validate_data(data, phase["dataset"], classes, train_count, test_count, reportable)
    data_sha = canonical_data_sha256(data)
    require(phase.get("data_sha256") == data_sha, "phase and canonical data manifest SHA-256 differ")
    split_info = {}
    if reportable:
        require(not {"train_fit_ids", "validation_ids", "validation_seed"} & phase.keys(),
                "reportable phase contains S/V selection fields")
        evaluation = splits["test"]
        train_hashes = {row["sha256"] for row in splits["train"].values()}
        split_info["shared_train_test_content_hashes"] = len(
            train_hashes & {row["sha256"] for row in evaluation.values()})
    else:
        train = splits["train"]
        ids, fit_sha, val_sha = selection_ids(phase, train, classes)
        evaluation = {sample_id: train[sample_id] for sample_id in ids}
        split_info.update(train_fit_ids_sha256=fit_sha, validation_ids_sha256=val_sha)

    expected = []
    seen_classes = set()
    offset = 0
    for size in sizes:
        seen_classes.update(order[offset:offset + size])
        offset += size
        expected.append({sample_id: row["original_class"] for sample_id, row in evaluation.items()
                         if row["original_class"] in seen_classes})
    stage_counts = [len(stage) for stage in expected]
    supplied_counts = phase.get("stage_eval_counts")
    require(supplied_counts == stage_counts and all(type(count) is int for count in supplied_counts),
            "stage evaluation counts differ from canonical samples")
    metadata = {key: phase[key] for key in (
        "phase", "method", "dataset", "seed", "eval_split", "reportable", "task_sizes", "class_order")}
    metadata.update(
        checkpoint_sha256=verify_checkpoint(checkpoint),
        class_order_sha256=order_pin,
        data_sha256=data_sha,
        phase_manifest_sha256=json_sha256(phase),
        stage_eval_counts=stage_counts,
        **split_info,
    )
    return metadata, expected


def score_predictions(protocol, predictions):
    """Score the ten stages of a run returned by check_protocol."""
    metadata, expected = protocol
    require(isinstance(predictions, list) and len(predictions) == len(expected),
            "predictions must contain exactly ten stage arrays")
    stages = []
    for index, (rows, truth) in enumerate(zip(predictions, expected), start=1):
        require(isinstance(rows, list), f"stage {index}: predictions must be an array")
        seen = set()
        seen_classes = set(truth.values())
        scored = []
        for row in rows:
            require(isinstance(row, dict) and set(row) == {"sample_id", "prediction"},
                    f"stage {index}: invalid prediction fields")
            sample_id, prediction = row["sample_id"], row["prediction"]
            require(is_token(sample_id) and sample_id in truth and sample_id not in seen,
                    f"stage {index}: unexpected or duplicate sample ID {sample_id!r}")
            require(type(prediction) is int and prediction in seen_classes,
                    f"stage {index}: prediction outside seen classes for {sample_id}")
            seen.add(sample_id)
            scored.append(dict(row, original_class=truth[sample_id]))
        require(len(seen) == len(truth), f"stage {index}: missing prediction IDs")
        c_t = sum(row["original_class"] == row["prediction"] for row in scored)
        n_t = len(truth)
        stages.append(dict(stage=index, c_t=c_t, n_t=n_t, A_t=100 * c_t / n_t,
                           predictions=sorted(scored, key=lambda row: row["sample_id"])))
    return dict(metadata, stages=stages, Abar=statistics.mean(stage["A_t"] for stage in stages),
                AT=stages[-1]["A_t"])


def report_metrics(row, test_count):
    counts = row.get("stage_eval_counts")
    require(isinstance(counts, list) and len(counts) == 10
            and all(type(count) is int and count > 0 for count in counts)
            and all(left < right for left, right in zip(counts, counts[1:]))
            and counts[-1] == test_count, "invalid reportable stage sizes")
    stages = row.get("stages")
    require(isinstance(stages, list) and len(stages) == len(counts), "missing scored stages")
    accuracies = []
    previous_truth = {}
    seen_class_count = 0
    class_count = len(row["class_order"])
    for index, (stage, count) in enumerate(zip(stages, counts), start=1):
        require(isinstance(stage, dict) and type(stage.get("stage")) is int and stage["stage"] == index
                and type(stage.get("n_t")) is int and stage["n_t"] == count
                and type(stage.get("c_t")) is int and 0 <= stage["c_t"] <= count,
                f"invalid score counts for stage {index}")
        predictions = stage.get("predictions")
        require(isinstance(predictions, list) and len(predictions) == count,
                f"missing scored predictions for stage {index}")
        truth = {}
        predicted_labels = set()
        correct = 0
        seen_class_count += row["task_sizes"][index - 1]
        for prediction in predictions:
            require(isinstance(prediction, dict)
                    and set(prediction) == {"sample_id", "original_class", "prediction"},
                    f"invalid scored prediction for stage {index}")
            sample_id, label, predicted = (prediction[key] for key in
                                           ("sample_id", "original_class", "prediction"))
            require(is_token(sample_id) and sample_id not in truth
                    and type(label) is int and 0 <= label < class_count
                    and type(predicted) is int, f"invalid scored ID or class for stage {index}")
            truth[sample_id] = label
            predicted_labels.add(predicted)
            correct += label == predicted
        classes = set(truth.values())
        require(previous_truth.items() <= truth.items() and classes == set(row["class_order"][:seen_class_count])
                and predicted_labels <= classes and correct == stage["c_t"],
                f"inconsistent scored predictions for stage {index}")
        previous_truth = truth
        accuracy = 100 * stage["c_t"] / count
        require(stage.get("A_t") == accuracy, f"inconsistent accuracy for stage {index}")
        accuracies.append(accuracy)
    metrics = {"Abar": statistics.mean(accuracies), "AT": accuracies[-1]}
    require(all(row.get(key) == value for key, value in metrics.items()), "inconsistent run accuracy")
    return metrics, json_sha256(previous_truth)


def mean_sd(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def aggregate_scores(rows):
    """Validate scored triplets and return per-dataset method and paired statistics."""
    grouped = {}
    data_pins = {}
    seed_pins = {}
    for row in rows:
        require(isinstance(row, dict) and row.get("reportable") is True
                and row.get("phase") in REPORTING_PHASES and row.get("eval_split") == "test",
                "aggregation requires reportable test scores")
        _, _, test_count, _, order_pin = run_spec(row)
        dataset, method, seed = (row[key] for key in ("dataset", "method", "seed"))
        data_sha = row.get("data_sha256")
        require(is_sha256(data_sha) and is_sha256(row.get("phase_manifest_sha256")),
                "missing or invalid manifest SHA-256")
        require(row.get("class_order_sha256") == order_pin, "incorrect class order for report seed")
        metrics, test_sha = report_metrics(row, test_count)
        data_signature = (data_sha, test_sha)
        require(data_pins.setdefault(dataset, data_signature) == data_signature,
                f"incomparable canonical data manifests for {dataset}")
        signature = (row["class_order_sha256"], row["stage_eval_counts"])
        require(seed_pins.setdefault((dataset, seed), signature) == signature,
                f"incomparable evaluation manifests for {dataset} seed {seed}")
        runs = grouped.setdefault(dataset, {}).setdefault(method, {})
        require(seed not in runs, f"duplicate score for {dataset}, {method}, seed {seed}")
        runs[seed] = metrics
    require(bool(grouped), "no score rows")
    output = {"primary": {}, "supplementary": {}}
    for dataset, methods in grouped.items():
        seeds = DATASETS[dataset][-1]
        require("M1-gate" in methods and len(methods) > 1,
                f"{dataset} requires M1-gate and a comparator")
        summaries, paired = {}, {}
        for method, runs in methods.items():
            require(runs.keys() == set(seeds), f"{dataset}, {method} requires exact seed triplet {seeds}")
            summaries[method] = {key: mean_sd([runs[seed][key] for seed in seeds])
                                 for key in ("Abar", "AT")}
        for method, runs in methods.items():
            if method == "M1-gate":
                continue
            paired[method] = {}
            for key in ("Abar", "AT"):
                deltas = [methods["M1-gate"][seed][key] - runs[seed][key] for seed in seeds]
                paired[method][key] = dict(mean_sd(deltas), positive_count=sum(d > 0 for d in deltas),
                                           by_seed=dict(zip(seeds, deltas)))
        section = "supplementary" if dataset == "cub" else "primary"
        output[section][dataset] = dict(methods=summaries, m1_gate_minus=paired)
    return output


def read_json(path):
    def unique_keys(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"duplicate JSON key in {path}")
        return obj

    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique_keys)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "score"):
        command = commands.add_parser(name)
        command.add_argument("phase")
        command.add_argument("data")
        command.add_argument("checkpoint")
        if name == "score":
            command.add_argument("predictions")
    commands.add_parser("aggregate").add_argument("scores", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.command == "aggregate":
            output = aggregate_scores([read_json(path) for path in args.scores])
        else:
            protocol = check_protocol(read_json(args.phase), read_json(args.data), args.checkpoint)
            output = score_predictions(protocol, read_json(args.predictions)) if args.command == "score" else protocol[0]
        print(json.dumps(output, sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
