"""RetroGOD — phần gắn vào Learner (mixin). Xem .md/RetroGOD_plan.md.

Gọi `_retro_after_task()` ở cuối `_train` (sau `_log_wp_tp`). Mọi bước bọc `rng_guard`
và không ghi vào trọng số mạng => `[MODE]` của run bật retro trùng run tắt.
"""
import hashlib
import json
import logging
from time import perf_counter
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from utils.null_space import rng_guard
from utils import retro as R


_ROUTING_SOURCE = {
    "m1route": "m1", "b1gate": "b1", "b1realgate": "b1real", "m1gate": "m1",
    "m1idgate": "m1id", "m1synthgate": "m1synth", "plattgate": "platt",
    "m1ncgate": "m1nc", "curgate": "cur", "pastgate": "past",     # 4B (.md/RetroGOD_4B_draft.md)
    "owgate": "ow", "twgate": "tw", "twplusgate": "twplus", "ow2gate": "ow2",   # 4C (.md/RetroGOD_4C_plan.md)
}
_GATED_VARIANTS = _ROUTING_SOURCE.keys() - {"m1route"}
_ROUND1_REFITS = ("m1", "m1id", "m1synth")
_ROUND1_VARIANTS = {"r0", "b1gate", "b1realgate", "m1idgate", "m1synthgate", "m1gate"}
_ROUND2_VARIANTS = _ROUND1_VARIANTS | {"plattgate"}
# 4B: exact arm sets per mode; the Round 1/2 sets above are never widened.
_STAGE4B_EXTRA = {"e1": frozenset({"m1ncgate"}), "e2": frozenset({"curgate", "pastgate"}),
                  "e1e2": frozenset({"m1ncgate", "curgate", "pastgate"})}
_STAGE4B_ARMS = frozenset().union(*_STAGE4B_EXTRA.values())
_STAGE4B_REFITS = ("cur", "past")
_E2_BUDGET, _E2_HOLDOUT, _E2_TRAIN = 500, 50, 450
_STAGE4B_NAMES = _STAGE4B_ARMS | frozenset(_STAGE4B_REFITS)   # public arm names and internal refit sources
# 4C / C1(b): one-way (ow), two-way (tw), one-way plus earlier tasks (twplus), resampled one-way noise arm (ow2).
_STAGE4C_ARMS = frozenset({"owgate", "twgate", "twplusgate", "ow2gate"})
_STAGE4C_REFITS = ("ow", "tw", "twplus", "ow2")
_STAGE4C_NAMES = _STAGE4C_ARMS | frozenset(_STAGE4C_REFITS)
_C1B_RT_TOL = 2e-3     # max relative difference allowed in the oracle round-trip against the bank


class RetroMixin:
    # ------------------------------------------------------------ khởi tạo
    def _retro_init(self):
        a = self.args
        self._rg_on = bool(a.get("retro", False))
        self._rg_round1 = a.get("rg_round1", False)
        self._rg_score_only = bool(a.get("rg_score_only", False))
        self._rg_round3 = bool(a.get("rg_round3", False))
        self._rg_stage4b = a.get("rg_stage4b") or None
        self._rg_stage4c = a.get("rg_stage4c") or None
        self._rg_task_accuracy = {} if (self._rg_round3 or self._rg_stage4b or self._rg_stage4c) else None
        if self._rg_score_only and not self._rg_round1:
            raise ValueError("rg_score_only requires rg_round1")
        if self._rg_stage4b is not None:
            if self._rg_stage4b not in _STAGE4B_EXTRA:
                raise ValueError(f"rg_stage4b must be one of {sorted(_STAGE4B_EXTRA)}, got {self._rg_stage4b!r}")
            if not (self._rg_on and self._rg_round1):
                raise ValueError("rg_stage4b requires retro and rg_round1")
            if self._rg_score_only or self._rg_round3:
                raise ValueError("rg_stage4b cannot be combined with rg_score_only or rg_round3")
        if self._rg_stage4c is not None:
            if self._rg_stage4c != "c1b":
                raise ValueError(f"rg_stage4c must be 'c1b', got {self._rg_stage4c!r}")
            if not (self._rg_on and self._rg_round1):
                raise ValueError("rg_stage4c requires retro and rg_round1")
            if self._rg_stage4b or self._rg_score_only or self._rg_round3:
                raise ValueError("rg_stage4c cannot be combined with rg_stage4b, rg_score_only or rg_round3")
            if getattr(self, "_ns_on", False):
                raise ValueError("rg_stage4c requires NullSplit off: the oracle relies on frozen feature paths")
            if not (a.get("rg_ood_bank", True) and a.get("rg_bank_per_task", 500) == _E2_BUDGET
                    and a.get("rg_val_frac", 0.1) == 0.1):
                raise ValueError("rg_stage4c requires the OOD bank with 500 samples per task and rg_val_frac 0.1")
        self._rg_c1b = self._rg_stage4c == "c1b"
        self._rg_e1 = self._rg_stage4b in ("e1", "e1e2")
        self._rg_e2 = self._rg_stage4b in ("e2", "e1e2")
        self._rg_e2_budget = a.get("rg_e2_budget", _E2_BUDGET)
        if "rg_e2_budget" in a and (not self._rg_e2 or type(self._rg_e2_budget) is not int
                                    or self._rg_e2_budget not in (430, 500)):
            raise ValueError("rg_e2_budget must be 430 or 500 and requires E2")
        self._rg_dump_dir = None
        if "rg_dump_dir" in a:
            if not self._rg_on or not a["rg_dump_dir"]:
                raise ValueError("rg_dump_dir requires RetroGOD and a destination")
            self._rg_dump_dir = Path(a["rg_dump_dir"])
            self._rg_dump_dir.mkdir(parents=True, exist_ok=True)
            if any(self._rg_dump_dir.iterdir()):
                raise FileExistsError(f"Prediction directory is not empty: {self._rg_dump_dir}")
        self._rg_prov = self._rg_e2 or self._rg_c1b
        if self._rg_e2 and not (a.get("rg_ood_bank", True) and a.get("rg_bank_per_task", 500) == _E2_BUDGET
                                and a.get("rg_val_frac", 0.1) == 0.1):
            raise ValueError("E2 requires the OOD bank with 500 samples per task and rg_val_frac 0.1")
        if self._rg_round3 and not (self._rg_on and self._rg_score_only and a["dataset"] == "cub"):
            raise ValueError("rg_round3 requires CUB with the Round 2 arms enabled")
        self._rg_platt = {}      # j -> điểm gốc của mẫu M1 (chỉ khi rg_score_only), xoá mỗi stage
        self._rg_stats = {}      # j -> HeadStats
        self._rg_real_score_stats = {}  # j -> (mean, population standard deviation + epsilon)
        self._rg_bank = {}       # j -> {t: tensor fp16 [n,768]} OOD thật của đầu j từ task t > j
        self._rg_bank_ids = {}   # E2: u -> khoá (u, i) int64 theo thứ tự hàng bank; chỉ để kiểm tra, không thuộc bộ nhớ phương pháp
        self._rg_bank_labels = {}  # E2: u -> nhãn lớp theo thứ tự hàng bank (chỉ để báo độ phủ)
        self._rg_e2_pairs = {}   # (t, j) -> {"compared": bool, "reason": str|None}, xoá mỗi stage
        self._rg_sub = {}        # 4C: u -> (dataset, chỉ số gốc, nhãn) của tập con tối đa rg_n_ood ảnh train của task u
        self._rg_c1b_order_cache = {}   # 4C: (u, tag) -> thứ tự hàng xoay vòng theo lớp
        self._rg_c1b_cache = {}  # 4C: (j, u) -> {vị trí: hàng fp16}; chỉ oracle, không thuộc bộ nhớ phương pháp
        self._rg_h0 = {}         # j -> (ID ảnh test, z_j tham chiếu)
        self._rg_cfg = dict(
            lambda_ood=a.get("rg_lambda_ood", 1.0), lambda_reg=a.get("rg_lambda_reg", 1e-3),
            epochs=a.get("rg_epochs", 5), lr=a.get("rg_lr", 1e-3),
            ood_loss=a.get("rg_ood_loss", "uniform"), margin_m=a.get("rg_margin_m", None),
            val_frac=a.get("rg_val_frac", 0.1), pseudo_per_class=a.get("rg_pseudo_per_class", 200),
            bs=256)

    # ------------------------------------------------------------ tiện ích
    def _rg_classes(self, t):
        a = sum(self.data_manager.get_task_size(u) for u in range(t))
        return np.arange(a, a + self.data_manager.get_task_size(t))

    def _rg_dataset(self, classes, source, n_max=None, tag=0, key=None):
        ds = self.data_manager.get_dataset(classes, source=source, mode="test")
        if n_max is not None and len(ds) > n_max:
            task_key = self._cur_task if key is None else key
            rs = np.random.RandomState(int(self.args["seed"]) * 1000 + task_key * 10 + tag + 7)
            ds = Subset(ds, np.sort(rs.choice(len(ds), n_max, replace=False)))
        return ds

    def _rg_loader(self, classes, source, n_max=None, tag=0, bs=None, key=None):
        ds = self._rg_dataset(classes, source, n_max, tag, key)
        return DataLoader(ds, batch_size=bs or self.args["batch_size"], shuffle=False, num_workers=8)

    def _rg_gen(self, t, j, tag=0):
        g = torch.Generator()
        g.manual_seed(int(self.args["seed"]) * 100003 + t * 997 + j * 31 + tag)
        return g

    # ------------------------------------------------------------ H0
    def _rg_h0_ref(self, j):
        ld = self._rg_loader(self._rg_classes(j), "test", n_max=64, bs=64, key=j)
        z, _, ids = R.extract_path_feats(self._network.backbone, ld, self._device, [j], return_ids=True)
        return ids, z[j]

    def _rg_h0_check(self, t):
        worst = 0.0
        for j in range(t):
            ids, z = self._rg_h0_ref(j)
            ref_ids, ref = self._rg_h0[j]
            if not torch.equal(ids, ref_ids):
                raise RuntimeError(f"H0 probe IDs differ for head {j} at task {t}")
            scale = ref.norm(dim=1).max().clamp_min(torch.finfo(ref.dtype).tiny)
            rel = ((z - ref).norm(dim=1).max() / scale).item()
            if not np.isfinite(rel):
                worst = rel
                break
            worst = max(worst, rel)
        logging.info("[RH0] task={} max_rel_drift={:.3e} (heads 0..{})".format(t, worst, t - 1))
        if self._rg_round1 and not 0 <= worst <= 1e-5:
            raise RuntimeError(f"Round 1 H0 failed at task {t}: {worst}")

    def _rg_store_ood(self, t, feats, labels, ids=None):
        if not self.args.get("rg_ood_bank", True):
            return
        keep = self.args.get("rg_bank_per_task", 500)
        if keep <= 0:
            return
        gen = self._rg_gen(t, t, tag=241)
        shuffled = torch.randperm(len(labels), generator=gen)
        classes = labels.unique()
        classes = classes[torch.randperm(len(classes), generator=gen)]
        groups = [shuffled[labels[shuffled] == label].tolist() for label in classes]
        by_round = zip_longest(*groups)
        indices = list(islice((i for group in by_round for i in group if i is not None), keep))
        for j, z in feats.items():
            self._rg_bank.setdefault(j, {})[t] = z[indices].half()
        if ids is not None and self._rg_prov:
            rows = torch.as_tensor(indices, dtype=torch.long)
            self._rg_bank_ids[t] = (torch.as_tensor(ids).long()[rows] + (int(t) << 40)).clone()
            self._rg_bank_labels[t] = torch.as_tensor(labels).long()[rows].clone()
        bank_bytes = sum(z.numel() * z.element_size() for tasks in self._rg_bank.values() for z in tasks.values())
        logging.info("[RBANK] task=%d stored_per_head=%d bytes=%d", t, len(indices), bank_bytes)

    # ------------------------------------------------------------ chính
    def _retro_after_task(self):
        if not getattr(self, "_rg_on", False):
            return
        variants = list(self.args.get("rg_variants", ["b1", "m1"]))
        wanted = list(dict.fromkeys(["r0", *variants]))
        if not self._rg_stage4b and _STAGE4B_NAMES & set(wanted):      # reject before any model or data access
            raise ValueError(f"4B arms {sorted(_STAGE4B_NAMES & set(wanted))} require rg_stage4b with rg_round1")
        if not self._rg_stage4c and _STAGE4C_NAMES & set(wanted):
            raise ValueError(f"4C arms {sorted(_STAGE4C_NAMES & set(wanted))} require rg_stage4c with rg_round1")
        t = self._cur_task
        net = self._network
        sources = dict.fromkeys(_ROUTING_SOURCE.get(v, v) for v in wanted[1:])
        if "plattgate" in wanted and not self._rg_score_only:
            raise ValueError("plattgate requires rg_score_only")
        if self._rg_score_only:
            if set(wanted) != _ROUND2_VARIANTS:
                raise ValueError("Round 2 requires all seven variants")
        elif self._rg_stage4b:
            required = _ROUND1_VARIANTS | _STAGE4B_EXTRA[self._rg_stage4b]
            if set(wanted) != required or len(variants) != len(set(variants)):
                raise ValueError(f"Stage 4B mode {self._rg_stage4b} requires exactly the arms {sorted(required)}")
        elif self._rg_stage4c:
            required = _ROUND1_VARIANTS | _STAGE4C_ARMS
            if set(wanted) != required or len(variants) != len(set(variants)):
                raise ValueError(f"Stage 4C requires exactly the arms {sorted(required)}")
        elif self._rg_round1 and set(wanted) != _ROUND1_VARIANTS:
            raise ValueError("Round 1 requires all six variants")
        if t == 0:
            logging.info("[RCFG] nb_tasks=%d variants=%s", self.data_manager.nb_tasks, ",".join(wanted))
            if self._rg_round1:
                meta_extra = {}
                if self._rg_stage4b:
                    meta_extra["stage4b"] = dict(mode=self._rg_stage4b, arms=sorted(_STAGE4B_EXTRA[self._rg_stage4b]),
                                                 budget=self._rg_e2_budget if self._rg_e2 else None,
                                                 train=self._rg_e2_budget * 9 // 10 if self._rg_e2 else None,
                                                 holdout=self._rg_e2_budget // 10 if self._rg_e2 else None)
                if self._rg_stage4c:
                    meta_extra["stage4c"] = dict(mode=self._rg_stage4c, arms=sorted(_STAGE4C_ARMS), budget=_E2_BUDGET,
                                                 train=_E2_TRAIN, holdout=_E2_HOLDOUT)
                if self._rg_score_only:
                    meta_extra["score_only"] = dict(platt_lambda=R.PLATT_LAMBDA, alpha_min=R.PLATT_ALPHA_MIN,
                                                    tol=R.PLATT_TOL, max_iter=R.PLATT_MAX_ITER)
                logging.info("[R1META] %s", json.dumps(dict(
                    dataset=self.args["dataset"], seed=self.args["seed"],
                    class_order=list(map(int, self.data_manager._class_order)),
                    train_counts=np.bincount(self.data_manager._train_targets).tolist(),
                    test_counts=np.bincount(self.data_manager._test_targets).tolist(),
                    refit=self._rg_cfg, provenance=self.args["rg_provenance"],
                    gpu=torch.cuda.get_device_name(self._device) if torch.device(self._device).type == "cuda" else None,
                    **meta_extra),
                    sort_keys=True))
        net.eval()
        original = self._rg_state_digest(net) if self._rg_round1 else None
        with rng_guard(), torch.no_grad():
            fc, bb = net.fc, net.backbone
            n_cls = self.data_manager.get_task_size(t)
            # (C0) thống kê task t trong không gian z_t
            ld = self._rg_loader(self._rg_classes(t), "train")
            z, y = R.extract_path_feats(bb, ld, self._device, [t])
            y = y - self._known_classes
            self._rg_stats[t] = R.HeadStats(z[t], y, n_cls, self.args.get("rg_shrink", 0.1))
            if "b1real" in sources and t not in self._rg_real_score_stats:
                self._rg_real_score_stats[t] = self._rg_measure_real_scores(fc, t, z[t], n_cls)
            del z, y
            logging.info("[RSTAT] task={} n={} bytes={}".format(t, self._rg_stats[t].n, self._rg_stats[t].nbytes()))
            # H0
            if t > 0:
                self._rg_h0_check(t)
            self._rg_h0[t] = self._rg_h0_ref(t)
            # (C1) OOD thật của task t cho các đầu cũ
            cur_ood = {}
            if t > 0:
                n_ood = self.args.get("rg_n_ood", 2000)
                ldo = self._rg_loader(self._rg_classes(t), "train", n_max=n_ood, tag=1)
                if self._rg_prov:
                    cur_ood, labels, cur_ids = R.extract_path_feats(bb, ldo, self._device, list(range(t)),
                                                                    return_ids=True)
                    if self._rg_c1b:
                        self._rg_c1b_check_subsample(t, labels, cur_ids)
                    self._rg_store_ood(t, cur_ood, labels, ids=cur_ids)
                else:
                    cur_ood, labels = R.extract_path_feats(bb, ldo, self._device, list(range(t)))
                    self._rg_store_ood(t, cur_ood, labels)
            # (C2, C3) các biến thể
            maps = {"r0": {j: fc.mapping_layer[j] for j in range(t + 1)}}
            calib = {"r0": None}
            consolidated = {}
            round1_calibration = {}
            self._rg_platt = {}
            if self._rg_round1:
                for j in range(t):
                    self._rg_round1_refits(j, t, cur_ood, consolidated)
                self._rg_e2_pairs = {}
                if self._rg_e2:
                    for j in range(t):
                        self._rg_e2_refits(j, t, consolidated)
                if self._rg_c1b and t > 0:
                    self._rg_c1b_refits(t, cur_ood, consolidated)
                for j, st in self._rg_stats.items():
                    zid, _ = st.sample(self._rg_cfg["pseudo_per_class"], self._rg_gen(t, j, tag=991))
                    round1_calibration[j] = zid
                bank = sum(z.numel() * z.element_size() for tasks in self._rg_bank.values() for z in tasks.values())
                stats = sum(st.nbytes() for st in self._rg_stats.values())
                probes = sum(z.numel() * z.element_size() for _, z in self._rg_h0.values())
                logging.info("[R1MEM] task=%d bank_bytes=%d stats_bytes=%d probe_bytes=%d retained_bytes=%d",
                             t, bank, stats, probes, bank + stats + probes)
                if self._rg_e2:     # provenance is verification-only: reported apart from the method's retained memory
                    nbytes = lambda store: sum(x.numel() * x.element_size() for x in store.values())
                    logging.info("[R4PROV] task=%d id_bytes=%d label_bytes=%d", t,
                                 nbytes(self._rg_bank_ids), nbytes(self._rg_bank_labels))
            for v in [*(u for u in sources if u != "platt"), *(u for u in sources if u == "platt")]:
                if v == "platt":      # sau B1: dùng lại nguyên hệ số B1 đã tính, không ước lượng lại
                    maps[v], calib[v] = self._rg_build_platt(t, calib["b1"])
                    if maps[v][t] is not maps["r0"][t]:
                        raise RuntimeError(f"Round 1 newest head changed at task {t}: {v}")
                elif self._rg_round1:
                    maps[v], calib[v] = self._rg_build_variant(v, t, cur_ood, consolidated, round1_calibration)
                    if maps[v][t] is not maps["r0"][t]:
                        raise RuntimeError(f"Round 1 newest head changed at task {t}: {v}")

                else:
                    maps[v], calib[v] = self._rg_build_variant(v, t, cur_ood, consolidated)
            if self._rg_stage4b:
                self._rg_log_r4map(t, maps, consolidated)
            self._rg_evaluate(t, wanted, maps, calib)
            if self._rg_round1:
                if original != self._rg_state_digest(net):
                    raise RuntimeError(f"Round 1 changed the GOD state at task {t}")
                logging.info("[R1STATE] task=%d unchanged=1 newest_original=1 sha256=%s", t, original)

    @staticmethod
    def _rg_state_digest(net):
        digest = hashlib.sha256()
        for name, module in net.named_modules():
            digest.update(f"{name}:{module.training}\n".encode())
        for name, tensor in [*net.named_parameters(), *net.named_buffers()]:
            digest.update(f"{name}:{tensor.shape}:{tensor.dtype}:{tensor.requires_grad}\n".encode())
            R.update_digest(digest, tensor)
        return digest.hexdigest()

    def _rg_round1_refits(self, j, t, cur_ood, consolidated):
        st, cfg = self._rg_stats[j], self._rg_cfg
        pool = self._rg_ood_for(j, t, cur_ood)
        counts = {t: len(cur_ood[j])}
        counts.update((u, len(z)) for u, z in self._rg_bank.get(j, {}).items() if u < t)
        if sum(counts.values()) != len(pool) or any(not j < u <= t for u in counts):
            raise RuntimeError(f"Round 1 invalid real pool for task {t}, head {j}")
        gen = self._rg_gen(t, j, tag=sum(map(ord, "m1")))
        schedule = R.RefitSchedule.from_pool(len(pool), cfg["val_frac"], gen)
        real_train, real_holdout = schedule.split(pool)
        del pool
        train_digest_m1 = R.tensor_sha256(real_train) if self._rg_score_only else None
        synth_gen = self._rg_gen(t, j, tag=652)
        synthetic = R.synth_outliers(st, len(schedule.permutation), synth_gen, tau=2.0)
        synthetic_train, synthetic_holdout = schedule.split(synthetic)
        del synthetic
        reference = None
        for variant, train, holdout in (("m1", real_train, real_holdout), ("m1id", None, None),
                                        ("m1synth", synthetic_train, synthetic_holdout)):
            start = perf_counter()
            result = R.consolidate_head(self._network.fc, j, st, train, cfg, self._device, gen,
                                        schedule=schedule, diagnostic_ood=real_holdout)
            _, info = result
            consolidated[variant, j] = result
            signature = tuple(info[k] for k in ("updates", "pseudo_sha256", "index_sha256"))
            if reference is None:
                reference = signature
            if signature != reference:
                raise RuntimeError(f"Round 1 refit schedules differ at task {t}, head {j}")
            logging.info("[R1REFIT] %s", json.dumps(dict(
                task=t, head=j, arm=variant, source_counts=counts, real_train=len(real_train),
                real_holdout=len(real_holdout), ood_train=info["n_ood"],
                ood_holdout=0 if holdout is None else len(holdout), updates=info["updates"],
                pseudo_train_draws=info["pseudo_train_draws"], pseudo_val_count=info["validation_id_count"],
                pseudo_sha256=info["pseudo_sha256"], index_sha256=info["index_sha256"],
                refit_seconds=perf_counter() - start), sort_keys=True))
        if self._rg_score_only:
            self._rg_platt_capture(j, t, st, schedule, real_train, real_holdout, reference, train_digest_m1)

    # ------------------------------------------------------------ 4C / C1(b): negative một chiều và hai chiều
    def _rg_c1b_subsample(self, u):
        """Tập con (tối đa rg_n_ood ảnh train) mà ngân hàng đã dùng cho task u: dataset, chỉ số gốc, nhãn."""
        if u not in self._rg_sub:
            ds = self._rg_dataset(self._rg_classes(u), "train", n_max=self.args.get("rg_n_ood", 2000), tag=1, key=u)
            if isinstance(ds, Subset):
                base, idx = ds.dataset, np.asarray(ds.indices)
            else:
                base, idx = ds, np.arange(len(ds))
            self._rg_sub[u] = (ds, idx, torch.as_tensor(np.asarray(base.labels)[idx]).long())
        return self._rg_sub[u]

    def _rg_c1b_check_subsample(self, t, labels, ids):
        """Tập con tái tạo phải khớp từng ảnh với tập con vừa trích ở stage t."""
        _, idx, lab = self._rg_c1b_subsample(t)
        if not (np.array_equal(np.asarray(ids), idx) and torch.equal(torch.as_tensor(labels).long(), lab)):
            raise RuntimeError(f"Stage 4C subsample of task {t} differs from the extracted one")

    def _rg_c1b_order(self, u, tag):
        """Thứ tự hàng của task u (xoay vòng theo lớp), cùng thuật toán với `_rg_store_ood`; tag 241 = ngân hàng."""
        if (u, tag) not in self._rg_c1b_order_cache:
            labels = self._rg_c1b_subsample(u)[2]
            gen = self._rg_gen(u, u, tag=tag)
            shuffled = torch.randperm(len(labels), generator=gen)
            classes = labels.unique()
            classes = classes[torch.randperm(len(classes), generator=gen)]
            groups = [shuffled[labels[shuffled] == label].tolist() for label in classes]
            self._rg_c1b_order_cache[u, tag] = [i for group in zip_longest(*groups) for i in group if i is not None]
        return self._rg_c1b_order_cache[u, tag]

    def _rg_c1b_take(self, u, q, tag=241):
        order = self._rg_c1b_order(u, tag)
        if len(order) < q:
            raise RuntimeError(f"Stage 4C task {u} has only {len(order)} sampled images, quota is {q}")
        return order[:q]

    def _rg_c1b_ow2_positions(self, u, q):
        """q hàng của task u, ưu tiên các hàng ngoài tập của `ow` (đủ ảnh thì hoàn toàn rời nhau)."""
        used = set(self._rg_c1b_take(u, q))
        second = self._rg_c1b_order(u, 242)
        return ([p for p in second if p not in used] + [p for p in second if p in used])[:q]

    def _rg_c1b_specs(self, j, t):
        """Nguồn của từng arm cho đầu j ở stage t: {arm: [(u, vị trí hàng trong tập con)]}."""
        later = list(range(j + 1, t + 1))
        every = [u for u in range(t + 1) if u != j]
        q_ow, q_tw = self._rg_past_quota(later, _E2_BUDGET), self._rg_past_quota(every, _E2_BUDGET)
        q_plus = self._rg_past_quota(list(range(j)), _E2_BUDGET) if j else {}
        spec = {"ow": [(u, self._rg_c1b_take(u, q_ow[u])) for u in later],
                "tw": [(u, self._rg_c1b_take(u, q_tw[u])) for u in every]}
        spec["twplus"] = spec["ow"] + [(u, self._rg_c1b_take(u, q)) for u, q in q_plus.items()]
        spec["ow2"] = [(u, self._rg_c1b_ow2_positions(u, q_ow[u])) for u in later]
        return spec

    def _rg_c1b_extract(self, u, heads, positions, batch_size=None, workers=8):
        """Đặc trưng đường j của các hàng `positions` (tập con của task u) cho từng đầu trong `heads`; khoá ảnh được kiểm."""
        ds, idx, _ = self._rg_c1b_subsample(u)
        loader = DataLoader(Subset(ds, positions), batch_size=batch_size or self.args["batch_size"], shuffle=False,
                            num_workers=workers)
        z, _, ids = R.extract_path_feats(self._network.backbone, loader, self._device, heads, return_ids=True)
        if not np.array_equal(np.asarray(ids), idx[positions]):
            raise RuntimeError(f"Stage 4C oracle extracted unexpected images for task {u}")
        return z

    def _rg_c1b_fetch(self, needs, t):
        """Điền bộ đệm oracle cho {(j, u): [vị trí]}; hàng của ngân hàng dùng nguyên, còn lại trích lại qua đường j."""
        missing = {}
        for (j, u), positions in needs.items():
            if u == t:
                continue
            cache = self._rg_c1b_cache.setdefault((j, u), {})
            rows = {p: r for r, p in enumerate(self._rg_c1b_order(u, 241)[:len(self._rg_bank[j][u])])} if u > j else {}
            for p in positions:
                if p in cache:
                    continue
                if p in rows:
                    cache[p] = self._rg_bank[j][u][rows[p]]
                else:
                    missing.setdefault(u, {}).setdefault(j, set()).add(p)
        start, count = perf_counter(), 0
        for u, by_head in sorted(missing.items()):
            heads = sorted(by_head)
            union = sorted(set().union(*by_head.values()))
            z = self._rg_c1b_extract(u, heads, union)
            for j in heads:
                cache = self._rg_c1b_cache.setdefault((j, u), {})
                for r, p in enumerate(union):
                    cache.setdefault(p, z[j][r].half())
            count += len(union) * len(heads)
        nbytes = sum(x.numel() * x.element_size() for c in self._rg_c1b_cache.values() for x in c.values())
        logging.info("[R4CORACLE] task=%d extracted_rows=%d cache_rows=%d cache_bytes=%d seconds=%.3f", t, count,
                     sum(len(c) for c in self._rg_c1b_cache.values()), nbytes, perf_counter() - start)

    def _rg_c1b_rows(self, j, u, positions, cur_ood, t):
        if u == t:
            return cur_ood[j][torch.as_tensor(positions, dtype=torch.long)].half().float()
        cache = self._rg_c1b_cache[j, u]
        return torch.stack([cache[p] for p in positions]).float()

    def _rg_c1b_roundtrip(self, t):
        """Trích lại vài hàng ngân hàng (u > j) bằng chính hàm trích của oracle và so với hàng đã lưu."""
        pairs = [(j, u) for j in range(t) for u in range(j + 1, t)]
        if not pairs:
            return
        for j, u in sorted({pairs[0], pairs[-1], pairs[len(pairs) // 2]}):
            positions = self._rg_c1b_order(u, 241)[:8]
            fresh = self._rg_c1b_extract(u, [j], positions, batch_size=8, workers=0)[j].half().float()
            stored = self._rg_bank[j][u][:len(positions)].float()
            rel = ((fresh - stored).abs().max() / stored.abs().max().clamp_min(1e-12)).item()
            logging.info("[R4CRT] task=%d head=%d source=%d n=%d rel_max=%.3e ids_match=1", t, j, u, len(positions), rel)
            if not rel <= _C1B_RT_TOL:
                raise RuntimeError(f"Stage 4C oracle round-trip failed at task {t}, head {j}, source {u}: {rel}")

    def _rg_c1b_refits(self, t, cur_ood, consolidated):
        """C1(b): refit khớp ngân sách cho mọi đầu cũ ở stage t bằng bốn nguồn negative (ow, tw, twplus, ow2)."""
        cfg = self._rg_cfg
        for u in range(t + 1):
            self._rg_c1b_subsample(u)
        specs = {j: self._rg_c1b_specs(j, t) for j in range(t)}
        needs = {}
        for j, spec in specs.items():
            for arm in _STAGE4C_REFITS:
                for u, positions in spec[arm]:
                    needs.setdefault((j, u), set()).update(positions)
        self._rg_c1b_fetch({k: sorted(v) for k, v in needs.items()}, t)
        self._rg_c1b_roundtrip(t)
        tag = sum(map(ord, "c1b"))
        for j in range(t):
            spec = specs[j]
            st = self._rg_stats[j]
            pools = {}
            for arm in _STAGE4C_REFITS:
                zs, keys, labs, lags = [], [], [], []
                for u, positions in spec[arm]:
                    _, idx, lab = self._rg_c1b_subsample(u)
                    zs.append(self._rg_c1b_rows(j, u, positions, cur_ood, t))
                    keys.append((u << 40) + torch.as_tensor(idx[positions]).long())
                    labs.append(lab[positions])
                    lags.append(torch.full((len(positions),), t - u, dtype=torch.long))
                pools[arm] = dict(z=torch.cat(zs), key=torch.cat(keys), lab=torch.cat(labs), lag=torch.cat(lags),
                                  sources={u: len(pos) for u, pos in spec[arm]})
                expected = 2 * _E2_BUDGET if (arm == "twplus" and j > 0) else _E2_BUDGET
                if len(pools[arm]["z"]) != expected or len(pools[arm]["key"].unique()) != expected:
                    raise RuntimeError(f"Stage 4C {arm} pool is not {expected} distinct samples at task {t}, head {j}")
            if j == 0 and not all(torch.equal(pools[a]["z"], pools["ow"]["z"]) and torch.equal(pools[a]["key"], pools["ow"]["key"])
                                  for a in ("tw", "twplus")):
                raise RuntimeError(f"Stage 4C head 0 pools differ between ow, tw and twplus at task {t}")
            gens = {a: self._rg_gen(t, j, tag=tag) for a in ("base", "plus")}
            gens["ow2"] = self._rg_gen(t, j, tag=tag + 1)      # ow2 resamples pseudo-IDs and the split as well as the rows
            schedules = {"base": R.RefitSchedule.from_pool(_E2_BUDGET, cfg["val_frac"], gens["base"]),
                         "ow2": R.RefitSchedule.from_pool(_E2_BUDGET, cfg["val_frac"], gens["ow2"])}
            if j > 0:
                schedules["plus"] = R.RefitSchedule.from_pool(2 * _E2_BUDGET, cfg["val_frac"], gens["plus"])
            else:
                schedules["plus"], gens["plus"] = schedules["base"], gens["base"]
            if (schedules["base"].n_train, schedules["base"].n_holdout) != (_E2_TRAIN, _E2_HOLDOUT):
                raise RuntimeError("Stage 4C budget split is not 450/50")
            reference, results = None, {}
            for arm in _STAGE4C_REFITS:
                pool, which = pools[arm], {"twplus": "plus", "ow2": "ow2"}.get(arm, "base")
                schedule, gen = schedules[which], gens[which]
                train, holdout = schedule.split(pool["z"])
                train_key, holdout_key = schedule.split(pool["key"])
                overlap = int(len(set(train_key.tolist()) & set(holdout_key.tolist())))
                if overlap:
                    raise RuntimeError(f"Stage 4C {arm} train and holdout share {overlap} samples at task {t}, head {j}")
                start = perf_counter()
                result = R.consolidate_head(self._network.fc, j, st, train, cfg, self._device, gen,
                                            schedule=schedule, diagnostic_ood=holdout)
                _, info = result
                consolidated[arm, j] = results[arm] = result
                signature = (info["updates"], info["pseudo_sha256"], info["index_sha256"])
                reference = signature if reference is None else reference
                if arm == "tw" and signature != reference:
                    raise RuntimeError(f"Stage 4C tw refit schedule differs from ow at task {t}, head {j}")
                if arm in ("twplus", "ow2") and info["updates"] != reference[0]:
                    raise RuntimeError(f"Stage 4C {arm} runs {info['updates']} updates, ow runs {reference[0]}, "
                                       f"at task {t}, head {j}")
                per_class = torch.unique(pool["lab"], return_counts=True)[1]
                lag_train, lag_holdout = schedule.split(pool["lag"])
                shared_with_ow = int(len(set(pool["key"].tolist()) & set(pools["ow"]["key"].tolist()))) if arm != "ow" else None
                logging.info("[R4CREFIT] %s", json.dumps(dict(
                    task=t, head=j, arm=arm, head_age=t - j, sources={str(u): n for u, n in pool["sources"].items()},
                    k=len(pool["sources"]), pool=len(pool["z"]), train=len(train), holdout=len(holdout),
                    source_lags_pre=self._rg_count_by(pool["lag"]), source_lags_train=self._rg_count_by(lag_train),
                    source_lags_holdout=self._rg_count_by(lag_holdout), classes=int(len(per_class)),
                    per_class_min=int(per_class.min()), per_class_max=int(per_class.max()),
                    updates=info["updates"], reuse=info["updates"] * cfg["bs"] / len(train),
                    pseudo_sha256=info["pseudo_sha256"], index_sha256=info["index_sha256"],
                    train_ids_sha256=R.tensor_sha256(train_key), holdout_ids_sha256=R.tensor_sha256(holdout_key),
                    id_overlap=overlap, shared_with_ow=shared_with_ow,
                    mapping_sha256=self._rg_mapping_digest(result[0]), refit_seconds=perf_counter() - start),
                    sort_keys=True))
            if j == 0:
                digests = {self._rg_mapping_digest(results[a][0]) for a in ("ow", "tw", "twplus")}
                logging.info("[R4C0] task=%d pools_equal=1 mapping_equal=%d", t, int(len(digests) == 1))

    # ------------------------------------------------------------ 4B / E2: nguồn negative
    @staticmethod
    def _rg_past_quota(tasks, budget):
        """floor(budget / k) mỗi task nguồn; phần dư cộng thêm 1 cho các task gần nhất."""
        base, extra = divmod(budget, len(tasks))
        nearest = sorted(tasks, reverse=True)[:extra]
        return {u: base + (u in nearest) for u in tasks}

    @staticmethod
    def _rg_mapping_digest(mapping):
        digest = hashlib.sha256()
        for name, tensor in sorted(mapping.state_dict().items()):
            digest.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
            R.update_digest(digest, tensor)
        return digest.hexdigest()

    @staticmethod
    def _rg_count_by(tags):
        """{str(tag): số hàng} theo thứ tự tag tăng dần."""
        keys, counts = torch.unique(tags, return_counts=True)
        return {str(int(k)): int(c) for k, c in zip(keys, counts)}

    def _rg_e2_refits(self, j, t, consolidated):
        """E2: hai refit khớp ngân sách E2 cho đầu j, hoặc dùng lại object M1 (phương án chung)."""
        budget = self._rg_e2_budget
        st, cfg = self._rg_stats[j], self._rg_cfg
        cur = self._rg_bank.get(j, {}).get(t)
        if cur is None or t not in self._rg_bank_ids:
            raise RuntimeError(f"Stage 4B bank rows or sample keys missing for task {t}, head {j}")
        sources = {u: z for u, z in sorted(self._rg_bank[j].items()) if j < u < t}
        expected = t - 1 - j
        if len(sources) != expected or any(u not in self._rg_bank_ids for u in sources):
            raise RuntimeError(f"Stage 4B bank is missing source tasks for task {t}, head {j}")
        counts = {u: len(z) for u, z in sources.items()}
        n_past, n_cur = sum(counts.values()), len(cur)
        reason = "empty" if n_past == 0 else "short" if min(n_cur, n_past) < budget else None
        compared = reason is None
        sizes = [self.data_manager.get_task_size(u) for u in sources]
        classes_bank = len({int(c) for u in sources for c in self._rg_bank_labels[u].unique()})
        logging.info("[R4POOL] %s", json.dumps(dict(
            task=t, head=j, current=n_cur, bank_counts={str(u): n for u, n in counts.items()},
            sources_present=len(sources), sources_expected=expected, classes_bank=classes_bank,
            classes_total=int(sum(sizes)), compared=compared, reason=reason), sort_keys=True))
        self._rg_e2_pairs[t, j] = dict(compared=compared, reason=reason)
        if not compared:
            consolidated["cur", j] = consolidated["past", j] = consolidated["m1", j]
            return
        quota = self._rg_past_quota(list(sources), budget)
        if any(counts[u] < quota[u] for u in sources):
            raise RuntimeError(f"Stage 4B source task too small for its quota at task {t}, head {j}: {counts} {quota}")
        pools = {}
        cur_rows = slice(0, budget)
        pools["cur"] = dict(
            z=cur[cur_rows].float(), key=self._rg_bank_ids[t][cur_rows], lab=self._rg_bank_labels[t][cur_rows],
            lag=torch.zeros(budget, dtype=torch.long), raw=cur.dtype)
        pools["past"] = dict(
            z=torch.cat([sources[u][:quota[u]].float() for u in sources], 0),
            key=torch.cat([self._rg_bank_ids[u][:quota[u]] for u in sources], 0),
            lab=torch.cat([self._rg_bank_labels[u][:quota[u]] for u in sources], 0),
            lag=torch.cat([torch.full((quota[u],), t - u, dtype=torch.long) for u in sources], 0),
            raw=next(iter(sources.values())).dtype)
        gen = self._rg_gen(t, j, tag=sum(map(ord, "e2")))
        schedule = R.RefitSchedule.from_pool(budget, cfg["val_frac"], gen)
        if (schedule.n_train, schedule.n_holdout) != (budget * 9 // 10, budget // 10):
            raise RuntimeError(f"Stage 4B budget split is not 90/10 for {budget}")
        reference = None
        for arm in _STAGE4B_REFITS:
            pool = pools[arm]
            if len(pool["z"]) != budget or len(pool["key"].unique()) != budget:
                raise RuntimeError(f"Stage 4B {arm} pool is not {budget} distinct samples at task {t}, head {j}")
            train, holdout = schedule.split(pool["z"])
            train_key, holdout_key = schedule.split(pool["key"])
            overlap = int(len(set(train_key.tolist()) & set(holdout_key.tolist())))
            if overlap:
                raise RuntimeError(f"Stage 4B {arm} train and holdout share {overlap} samples at task {t}, head {j}")
            start = perf_counter()
            result = R.consolidate_head(self._network.fc, j, st, train, cfg, self._device, gen,
                                        schedule=schedule, diagnostic_ood=holdout)
            _, info = result
            consolidated[arm, j] = result
            signature = tuple(info[k] for k in ("updates", "pseudo_sha256", "index_sha256"))
            reference = signature if reference is None else reference
            if signature != reference:
                raise RuntimeError(f"Stage 4B refit schedules differ at task {t}, head {j}")
            per_class = torch.unique(pool["lab"], return_counts=True)[1]
            lag_train, lag_holdout = schedule.split(pool["lag"])
            logging.info("[R4REFIT] %s", json.dumps(dict(
                task=t, head=j, arm=arm, head_age=t - j, budget=budget, train=len(train), holdout=len(holdout),
                source_lags_pre=self._rg_count_by(pool["lag"]),
                source_lags_train=self._rg_count_by(lag_train),
                source_lags_holdout=self._rg_count_by(lag_holdout),
                classes=int(len(per_class)), per_class_min=int(per_class.min()), per_class_max=int(per_class.max()),
                updates=info["updates"], reuse=info["updates"] * cfg["bs"] / len(train),
                dtype=f"{str(pool['raw']).removeprefix('torch.')}->{str(train.dtype).removeprefix('torch.')}",
                pseudo_sha256=info["pseudo_sha256"], index_sha256=info["index_sha256"],
                train_ids_sha256=R.tensor_sha256(train_key), holdout_ids_sha256=R.tensor_sha256(holdout_key),
                id_overlap=overlap, refit_seconds=perf_counter() - start), sort_keys=True))

    def _rg_log_r4map(self, t, maps, consolidated):
        """[R4MAP]: mỗi (t, j) có hash mapping M1 và của arm mới, cờ dùng chung object khi bắt buộc."""
        arms = {"m1nc": "m1ncgate" in _STAGE4B_EXTRA[self._rg_stage4b],
                "cur": self._rg_e2, "past": self._rg_e2}
        original = self._network.fc.mapping_layer
        for j in range(t):
            m1 = maps["m1"][j]
            if m1 is original[j] or m1 is not consolidated["m1", j][0]:
                raise RuntimeError(f"Stage 4B M1 mapping is not the relearned object at task {t}, head {j}")
            record = dict(task=t, head=j, m1_sha256=self._rg_mapping_digest(m1), arms={})
            for source, on in arms.items():
                if not on or source not in maps:
                    continue
                shared = maps[source][j] is m1
                if source == "m1nc":
                    required = True
                else:
                    required = not self._rg_e2_pairs[t, j]["compared"]
                if shared != required:
                    raise RuntimeError(f"Stage 4B {source} mapping sharing violates the design at task {t}, head {j}")
                digest = self._rg_mapping_digest(maps[source][j])
                if not shared and (maps[source][j] is original[j] or digest == self._rg_mapping_digest(original[j])):
                    raise RuntimeError(f"Stage 4B {source} mapping is the original head at task {t}, head {j}")
                record["arms"][source] = dict(sha256=digest, shared_with_m1=shared, shared_required=required)
            logging.info("[R4MAP] %s", json.dumps(record, sort_keys=True))

    def _rg_orig_scores(self, j, z, n_cls):
        """Max-logit of the ORIGINAL head j on the valid ETF columns, float64 numpy."""
        fc = self._network.fc
        out = []
        for batch in z.split(self._rg_cfg["bs"]):
            lg = R.head_logits(fc, fc.mapping_layer[j], batch.to(self._device))[:, :n_cls]
            out.append(lg.max(1)[0].double().cpu().numpy())
        return np.concatenate(out)

    def _rg_platt_capture(self, j, t, st, schedule, real_train, real_holdout, reference, train_digest_m1):
        """Replay M1's draws and keep only the original-head scores (1-D); no refit-time accounting."""
        start = perf_counter()
        n_cls, bs = st.n_cls, self._rg_cfg["bs"]
        fc = self._network.fc
        replay = R.replay_refit_draws(
            st, schedule, self._rg_cfg,
            lambda zid: R.head_logits(fc, fc.mapping_layer[j], zid.to(self._device))[:, :n_cls].max(1)[0].double().cpu().numpy())
        if (replay["updates"], replay["pseudo_sha256"], replay["index_sha256"]) != reference:
            raise RuntimeError(f"Round 2 replay differs from M1 at task {t}, head {j}")
        train_digest_fit = R.tensor_sha256(real_train)
        if train_digest_fit != train_digest_m1:
            raise RuntimeError(f"Round 2 real_train changed between M1 and fit at task {t}, head {j}")
        train_scores = self._rg_orig_scores(j, real_train, n_cls)
        self._rg_platt[j] = dict(
            pos=replay["pseudo_scores"], neg=train_scores[replay["indices"].numpy()],
            val_pos=self._rg_orig_scores(j, replay["validation_z"], n_cls),
            val_neg=self._rg_orig_scores(j, real_holdout, n_cls) if len(real_holdout) else np.empty(0),
            updates=replay["updates"], pseudo_sha256=replay["pseudo_sha256"],
            index_sha256=replay["index_sha256"], train_sha256_m1=train_digest_m1,
            train_sha256_fit=train_digest_fit, score_seconds=perf_counter() - start)

    # ------------------------------------------------------------ xây biến thể
    def _rg_measure_real_scores(self, fc, j, feats, n_cls):
        """Measure masked original-head scores on the current task's training examples."""
        total = square_total = 0.0
        for batch in feats.split(self._rg_cfg["bs"]):
            logits = R.head_logits(fc, fc.mapping_layer[j], batch.to(self._device))
            scores = logits[:, :n_cls].max(1).values.double()
            total += scores.sum().item()
            square_total += scores.square().sum().item()
        mean = total / len(feats)
        variance = max(square_total / len(feats) - mean ** 2, 0.0)
        return mean, variance ** 0.5 + 1e-6

    def _rg_ood_for(self, j, t, cur_ood):
        parts = [cur_ood[j].float()]
        if self.args.get("rg_ood_bank", True):
            for u, zz in self._rg_bank.get(j, {}).items():
                if u < t:
                    parts.append(zz.float())
        return torch.cat(parts, 0)

    def _rg_build_variant(self, v, t, cur_ood, consolidated, round1_calibration=None):
        """Trả (maps{j}, calib{j:(a,b)}). v: b1 | b1real | m1 | m1nc | m1synth."""
        if v == "platt":
            raise RuntimeError("plattgate is built by _rg_build_platt after B1")
        fc = self._network.fc
        cfg = self._rg_cfg
        maps, cal = {}, {}
        formula = "m1" if v == "m1nc" else v
        retrain = formula in _ROUND1_REFITS or formula in _STAGE4B_REFITS or formula in _STAGE4C_REFITS
        use_cal = v != "m1nc"
        new_synth = not self._rg_round1 and (bool(self.args.get("rg_new_synth", False)) or formula == "m1synth")
        for j in range(t + 1):
            st = self._rg_stats[j]
            maps[j] = fc.mapping_layer[j]
            if retrain and (j < t or new_synth):
                key = (formula, j)
                if key not in consolidated:
                    if self._rg_round1:
                        raise RuntimeError(f"Missing Round 1 refit for task {t}, head {j}, arm {formula}")
                    gen = self._rg_gen(t, j, tag=sum(ord(c) for c in formula))
                    real = j < t and formula != "m1synth"
                    if real:
                        ood = self._rg_ood_for(j, t, cur_ood)
                    else:
                        n = self.args.get("rg_n_ood", 2000)
                        ood = R.synth_outliers(st, n, gen, self.args.get("rg_synth_tau", 2.0))
                    consolidated[key] = R.consolidate_head(fc, j, st, ood, cfg, self._device, gen, real)
                maps[j], info = consolidated[key]
                logging.info("[RCONS] task={} variant={} head={} acc {:.3f}->{:.3f} auc {:.3f}->{:.3f} n_ood={}".format(
                    t, v, j, info["acc_before"], info["acc_after"],
                    info["auc_before"], info["auc_after"], info["n_ood"]))
            if v == "b1real":
                mean, scale = self._rg_real_score_stats[j]
                cal[j] = 1.0 / scale, -mean / scale
            elif use_cal:
                if round1_calibration is None:
                    zid, _ = st.sample(cfg["pseudo_per_class"], self._rg_gen(t, j, tag=991))
                else:
                    zid = round1_calibration[j]
                    digest = hashlib.sha256()
                    R.update_digest(digest, zid)
                    logging.info("[R1CAL] task=%d head=%d arm=%s n=%d sha256=%s",
                                 t, j, v, len(zid), digest.hexdigest())
                s_id = R.head_logits(fc, maps[j], zid.to(self._device))[:, :st.n_cls].max(1)[0].cpu().numpy()
                s_ood = None
                if self.args.get("rg_calib", "z") == "logistic" and j < t:
                    zo = self._rg_ood_for(j, t, cur_ood)
                    s_ood = R.head_logits(fc, maps[j], zo.to(self._device))[:, :st.n_cls].max(1)[0].cpu().numpy()
                cal[j] = R.calibrate_head(s_id, s_ood, self.args.get("rg_calib", "z"))
        return maps, (cal if use_cal else None)

    def _rg_build_platt(self, t, b1_calib):
        """Original mappings; per-old-head positive affine on B1-scored max-logits, no further z-score.

        `b1_calib` is the B1-gate arm's own {j: (a, b)}, reused as is."""
        if not (self._rg_round1 and self._rg_score_only) or b1_calib is None:
            raise RuntimeError("plattgate requires rg_round1, rg_score_only and the B1 coefficients")
        fc, maps, cal = self._network.fc, {}, {}
        for j in range(t + 1):
            maps[j] = fc.mapping_layer[j]
            a1, b1 = b1_calib[j]
            if j == t:      # đầu mới nhất: chỗ trống B1, không tham gia argmax đầu cũ
                cal[j] = (a1, b1)
                continue
            d = self._rg_platt[j]
            zp, zn = a1 * d["pos"] + b1, a1 * d["neg"] + b1
            start = perf_counter()
            fit = R.fit_platt_affine(zp, zn)
            fit_seconds = perf_counter() - start
            alpha, beta = fit["alpha"], fit["beta"]
            cal[j] = (alpha * a1, alpha * b1 + beta)
            zv, zh = a1 * d["val_pos"] + b1, a1 * d["val_neg"] + b1
            uv, uh = alpha * zv + beta, alpha * zh + beta
            if not len(zh) or not len(zv):
                raise RuntimeError(f"Round 2 requires a non-empty holdout and validation set at task {t}, head {j}")
            same_ranks = len(np.unique(np.concatenate([zv, zh]))) == len(np.unique(np.concatenate([uv, uh])))
            auc_before, auc_after = R._auc(zv, zh), R._auc(uv, uh)
            if same_ranks and abs(auc_before - auc_after) > 1e-12:
                raise RuntimeError(f"Platt changed holdout AUROC without new ties at task {t}, head {j}")
            # ties exactly as the evaluator produces them: float32 raw scores, composed coefficients
            raw_v, raw_h = d["val_pos"], d["val_neg"]
            b1_f32 = np.concatenate([R.evaluator_scores(raw_v, a1, b1), R.evaluator_scores(raw_h, a1, b1)])
            pl_v, pl_h = R.evaluator_scores(raw_v, *cal[j]), R.evaluator_scores(raw_h, *cal[j])
            diag = dict(
                auc_before=auc_before, auc_after=auc_after,
                auc_after_f32=R._auc(pl_v.astype(np.float64), pl_h.astype(np.float64)),
                ties_raw=R.count_ties(np.concatenate([raw_v, raw_h]).astype(np.float32)),
                ties_before_f64=R.count_ties(np.concatenate([zv, zh])),
                ties_after_f64=R.count_ties(np.concatenate([uv, uh])),
                ties_before_f32=R.count_ties(b1_f32),
                ties_after_f32=R.count_ties(np.concatenate([pl_v, pl_h])),
                logloss_holdout_before=R.balanced_logloss(zv, zh),
                logloss_holdout_after=R.balanced_logloss(uv, uh))
            logging.info("[R2PLATT] %s", json.dumps(dict(
                task=t, head=j, alpha=alpha, beta=beta, a_b1=a1, b_b1=b1, a=cal[j][0], b=cal[j][1],
                iterations=fit["iterations"], grad_norm=fit["grad_norm"], boundary=fit["boundary"],
                n_pos=len(zp), n_neg=len(zn), n_val_pos=len(zv), n_holdout=len(zh),
                fit_seconds=fit_seconds, score_seconds=d["score_seconds"], updates=d["updates"],
                pseudo_sha256=d["pseudo_sha256"], index_sha256=d["index_sha256"],
                real_train_sha256_m1=d["train_sha256_m1"], real_train_sha256_fit=d["train_sha256_fit"],
                logloss_train_before=R.balanced_logloss(zp, zn),
                logloss_train_after=R.balanced_logloss(alpha * zp + beta, alpha * zn + beta),
                **diag), sort_keys=True))
        return maps, cal

    # ------------------------------------------------------------ đánh giá
    def _rg_log_task_accuracy(self, stage, variant, true_tasks, ok_all, ok_tp, last):
        by_stage = self._rg_task_accuracy.setdefault(variant, [])
        if len(by_stage) != stage:
            raise RuntimeError(f"Round 3 task accuracy stage out of order: {variant} at {stage}")
        per_task = []
        for task in range(stage + 1):
            mask = true_tasks == task
            n = int(mask.sum())
            if n == 0:
                raise RuntimeError(f"Round 3 task {task} has no test samples at stage {stage}")
            correct = int(ok_all[mask].sum())
            routed = int(ok_tp[mask].sum())
            per_task.append(np.around(np.array([correct, routed]) * 100 / n, decimals=2))
            logging.info("[RTASK] stage=%d arm=%s true=%d correct=%d routed=%d n=%d",
                         stage, variant, task, correct, routed, n)
        by_stage.append(per_task)
        if last:
            # Match trainer.py: the peak includes the final stage, and the newest task is excluded.
            forgetting = np.mean([np.max([row[task] for row in by_stage[task:]], axis=0) - per_task[task]
                                  for task in range(stage)], axis=0)
            logging.info("[RFORGET] arm=%s tasks=%d all_pp=%.6f tp_pp=%.6f",
                         variant, stage, *forgetting)

    def _rg_prediction_ids(self, local_ids, labels, class_count):
        dm = self.data_manager
        # get_dataset groups examples by incremental class, preserving original order within each class.
        seen = np.flatnonzero(dm._test_targets < class_count)
        ordered = seen[np.argsort(dm._test_targets[seen], kind="stable")]
        if not np.array_equal(local_ids, np.arange(len(ordered))):
            raise RuntimeError("Prediction loader changed the ordered test sample IDs")
        ids = ordered
        observed = self.test_loader.dataset
        if (len(observed) != len(ids) or not np.array_equal(labels, dm._test_targets[ids])
                or not np.array_equal(observed.images, dm._test_data[ids])):
            raise RuntimeError("Prediction loader sample identities differ from the original test split")
        return ids

    def _rg_save_predictions(self, stage, ids, labels, predictions, last):
        directory = self._rg_dump_dir
        path = directory / f"stage_{stage}.npz"
        with path.open("xb") as stream:
            np.savez(stream, ids=ids, labels=labels, **predictions)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        logging.info("[RPRED] stage=%d file=%s sha256=%s ids_sha256=%s", stage, path.name,
                     digest, hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest())
        if last:
            dm = self.data_manager
            if dm.use_path:
                root = Path(self.args["rg_provenance"]["data_root"])
                paths = [Path(p).relative_to(root).as_posix() for p in dm._test_data[ids]]
            else:
                paths = [""] * len(ids)
            with (directory / "samples.npz").open("xb") as stream:
                np.savez(stream, ids=ids, paths=np.asarray(paths, dtype=str), class_order=dm._class_order)

    def _rg_evaluate(self, t, variants, maps, calib):
        fc, bb = self._network.fc, self._network.backbone
        bounds, k = [], 0
        for u in range(t + 1):
            sz = self.data_manager.get_task_size(u)
            bounds.append((k, k + sz))
            k += sz
        task_of = np.concatenate([np.full(b - a, u) for u, (a, b) in enumerate(bounds)])
        Z = {j: [] for j in range(t + 1)}
        Y = []
        dump = getattr(self, "_rg_dump_dir", None) is not None
        local_ids, predictions = [], {}
        bb.eval()
        for indices, x, y in self.test_loader:
            if dump:
                local_ids.append(indices.numpy())
            x = x.to(self._device)
            for j in range(t + 1):
                f, _ = bb(x, [j])
                Z[j].append(f.float().cpu())
            Y.append(y)
        Z = {j: torch.cat(v, 0) for j, v in Z.items()}
        Y = torch.cat(Y, 0).numpy()
        ids = self._rg_prediction_ids(np.concatenate(local_ids), Y, k) if dump else None
        tg_task = task_of[Y]
        last = (t == self.data_manager.nb_tasks - 1)
        shared_sources = {_ROUTING_SOURCE[v] for v in variants if v in _ROUTING_SOURCE}
        if shared_sources:
            shared_sources.add("r0")
        cached = {}

        def score_heads(v):
            if v in cached:
                return cached[v]
            S = []   # điểm (đã hiệu chỉnh) mỗi đầu  [N,t+1]
            C = []   # lớp dự đoán trong đầu
            scores = []
            invalid = {}
            for j, (a, b) in enumerate(bounds):
                lg = R.head_logits(fc, maps[v][j], Z[j].to(self._device)).cpu()
                valid = b - a
                if lg.shape[1] > valid:
                    invalid[j] = int((lg.argmax(1) >= valid).sum())
                mx, am = lg[:, :valid].max(1)
                scores.append(mx.numpy())
                if calib[v] is not None:
                    a, b = calib[v][j]
                    mx = a * mx + b
                S.append(mx); C.append(am)
            result = torch.stack(S, 1), torch.stack(C, 1), scores, invalid
            if v in shared_sources:
                cached[v] = result
            return result

        chosen = {}
        for v in variants:
            S, C, scores, invalid = score_heads(_ROUTING_SOURCE.get(v, v))
            for j, unused in invalid.items():
                logging.info("[RINVALID] task=%d variant=%s head=%d wins=%d", t, v, j, unused)
            if v in _ROUTING_SOURCE:
                r0_scores, C, _, _ = score_heads("r0")
            if v in _GATED_VARIANTS and t > 0:
                r0_route = r0_scores.argmax(1)
                head = torch.where(r0_route == t, t, S[:, :t].argmax(1)).numpy()
            else:
                head = S.argmax(1).numpy()
            cls_pred = np.array([bounds[head[i]][0] + int(C[i, head[i]]) for i in range(len(Y))])
            if dump:
                predictions[f"{v}_head"], predictions[f"{v}_prediction"] = head, cls_pred
            ok_tp = head == tg_task
            ok_all = cls_pred == Y
            chosen[v] = (head, ok_all)
            ok_wp = np.array([bounds[tg_task[i]][0] + int(C[i, tg_task[i]]) for i in range(len(Y))]) == Y
            if self._rg_round1:
                if v == "r0":
                    base_head, base_pred, base_wp = head, cls_pred, ok_wp
                    base_classes = C
                else:
                    fixed_gate = np.array_equal(head == t, base_head == t)
                    fixed_class = torch.equal(C, base_classes)
                    fixed_wp = np.array_equal(ok_wp, base_wp)
                    stage0 = t != 0 or np.array_equal(cls_pred, base_pred)
                    if not all((fixed_gate, fixed_class, fixed_wp, stage0)):
                        raise RuntimeError(f"Round 1 routing invariant failed at task {t}, variant {v}")
                    if v == "plattgate" and t <= 1 and not np.array_equal(cls_pred, base_pred):
                        raise RuntimeError(f"Round 2 plattgate differs from R0 at task {t}")
                    if v in _STAGE4B_ARMS and t <= 1 and not np.array_equal(cls_pred, base_pred):
                        raise RuntimeError(f"Stage 4B {v} differs from R0 at task {t}")
                    if v in _STAGE4C_ARMS and t <= 1 and not np.array_equal(cls_pred, base_pred):
                        raise RuntimeError(f"Stage 4C {v} differs from R0 at task {t}")
                    logging.info("[R1GATE] task=%d arm=%s gate=1 classes=1 wp=1 stage0=1", t, v)
            def fmt(mask):
                n = max(int(mask.sum()), 1)
                return "TP={:.2f} WP={:.2f} ALL={:.2f} n={}".format(
                    100 * ok_tp[mask].sum() / n, 100 * ok_wp[mask].sum() / n,
                    100 * ok_all[mask].sum() / n, int(mask.sum()))
            allm = np.ones(len(Y), bool)
            newm = tg_task == t
            logging.info("[RETRO] task={} variant={} total: {} | old: {} | new: {}".format(
                t, v, fmt(allm), fmt(~newm), fmt(newm)))
            if self._rg_task_accuracy is not None:
                self._rg_log_task_accuracy(t, v, tg_task, ok_all, ok_tp, last)
            # AUROC mỗi đầu (điểm gốc max-logit, đơn điệu với hiệu chỉnh)
            if not self._rg_round1:
                aucs = []
                for j, mx in enumerate(scores):
                    pos, neg = mx[tg_task == j], mx[tg_task != j]
                    aucs.append(R._auc(pos, neg) if len(pos) and len(neg) else float("nan"))
                logging.info("[RAUC] task={} variant={} {}".format(
                    t, v, " ".join("h{}={:.4f}".format(j, a) for j, a in enumerate(aucs))))
            if last or self.args.get("rg_rtcm_every", False):
                for u in range(t + 1):
                    row = np.bincount(head[tg_task == u], minlength=t + 1)
                    logging.info("[RTCM] task={} variant={} true={}: {}".format(
                        t, v, u, " ".join(str(int(c)) for c in row)))
        if "plattgate" in chosen:
            head, ok_p = chosen["plattgate"]
            old = chosen["r0"][0] != t
            if t > 0:
                diff = int((head[old] != chosen["b1gate"][0][old]).sum())
                logging.info("[R2ROUTE] task=%d arm=plattgate old_gated=%d old_head_differs_from_b1gate=%d zero_diff_warning=%d",
                             t, int(old.sum()), diff, int(diff == 0 and t >= 2))
            ok_m = chosen["m1gate"][1]
            logging.info("[R2PAIR] task=%d plattgate_only=%d m1gate_only=%d", t,
                         int((ok_p & ~ok_m).sum()), int((~ok_p & ok_m).sum()))
        if dump:
            self._rg_save_predictions(t, ids, Y, predictions, last)
