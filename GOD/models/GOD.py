import logging
import numpy as np
import torch
from torch import nn
from torch.serialization import load
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import IncrementalNet_ETF_mutli_lora
from models.base import BaseLearner
from utils.toolkit import target2onehot, tensor2numpy
from utils.toolkit import count_parameters
from sklearn.metrics import confusion_matrix
num_workers = 8


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self._network = IncrementalNet_ETF_mutli_lora(args, True)
        self.k_strategy = args.get("k_strategy", "fixed")
        self.split_strategy = args.get("split_strategy", "fixed")
        self.lora_ids = []
        self._means = None
        self._old_network =None
        self.all_ema3 = []
        # E21-gap (fix_baseline.md mục 8): mode "A" (k = e21_k_low + gates + F4) or "B" (k = e21_k_high, no gates),
        # decided once at task 1 from a held-out generalization-gap probe.
        self._e21_mode = None
        self._e21_k = None
        # Soft-k (stage 1): gate_learn = "train" (default, earlier behaviour) or "heldout" (gates on
        # gate_ho_blocks learned on a held-out split of the task's data during the first gate_ho_epochs epochs).
        self.gate_learn = str(args.get("gate_learn", "train"))
        if self.gate_learn not in ("train", "heldout"):
            raise ValueError("gate_learn must be 'train' or 'heldout', got {!r}".format(self.gate_learn))
        self._softk = None
        # TRACE (trunk-anchored replay for cross-task exposure); off when trace_lambda = 0 (earlier behaviour).
        self.trace_lambda = float(args.get("trace_lambda", 0.0))
        self._trace_M = None      # [classes seen, 2, d]: per-class mean of the trunk [CLS] token and of the mean patch token
        self._trace_S = None      # same shape: per-dimension std (used only with trace_std)
        self._trace_tasks = []    # task id -> (first class, end class)
        self._trace_acc = None    # running sums for the [TRACE] line of the current task
        # ReGOD: calibrated task router on the Coarse (EMA) feature; post-hoc, does not change training.
        self.regod = bool(args.get("regod", False))
        self._ca = None           # Coarse-space class statistics + unified cosine classifier
        self._ca_old = None       # Coarse features of the current task's images under the previous Coarse model
        self._regod_hist = {}     # mode -> accuracy curve

    def after_task(self):
        self._known_classes = self._total_classes


    def incremental_train(self, data_manager):
        self.data_manager = data_manager
        self._cur_task += 1
        self._network._cur_task +=1
        self._total_classes = self._known_classes + data_manager.get_task_size(
            self._cur_task
        )
        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
            mode="train",
        )
        self.train_loader_warm = DataLoader(
            train_dataset, batch_size=16, shuffle=True, num_workers=num_workers
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.args["batch_size"], shuffle=True, num_workers=num_workers
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.args["batch_size"], shuffle=False, num_workers=num_workers
        )
        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
    def _train(self, train_loader, test_loader):
        if self._cur_task == 0:
            self._network.backbone.add_task()
            self._network.update_simplefc(self._total_classes)
            self._network.to(self._device)
            self._network.update_fc(self.args["increment"], self.args["hidden"], self.args["increment"])
            self._network.fc.add_task_layer()
            self._network.to(self._device)
            optimizer = optim.SGD(
                self._network.parameters(),
                momentum=0.9,
                lr=self.args["init_lr"],
                weight_decay=self.args["init_weight_decay"],
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args['init_epoch'],
                                                             eta_min=self.args['min_lr'])
            self._init_train(train_loader, test_loader, optimizer, scheduler)
            self._network.backbone.startEMA()
            if self.trace_lambda > 0:
                self._trace_stats()   # trunk (LoRA 0) is frozen from here on: these statistics never drift
            result3 = self._compute_accuracy_EMA_Task(self._network, test_loader,Top=3)
            self.all_ema3.append(result3['top1_accuracy'])
            if self.regod:
                self._regod_end_task(test_loader)
        else:
            self._network.backbone.add_task()
            self.lora_ids.append(self._cur_task)
            # Build the new task head first so the warm-up profiler can run a
            # real forward/backward through the current task.
            self._network.update_simplefc(self._total_classes)
            self._network.to(self._device)
            self._network.fc.add_task_layer()
            self._network.to(self._device)

            # --- Level-1 Macro: decide the per-task split point k_t ---
            if self.split_strategy == "dynamic":
                # E19: profile_ref = "current" (earlier behaviour: newest LoRA + its gates) or "shared"
                # (fixed reference model = LoRA 0 on every block, no gates -> score depends only on the data).
                ref = str(self.args.get("profile_ref", "current"))
                fisher, k_t, kinfo = self._profile_split(ref)
                logging.info(
                    "[DynamicSplit] task {}: k_t={} info={} fisher={} ref={}".format(
                        self._cur_task, k_t, kinfo,
                        ["{:.2e}".format(v) for v in fisher], ref)
                )
                if self.args.get("profile_log", False):
                    self._log_profile_cmp(k_t)
            elif self.split_strategy == "e21_gap":
                # E21-gap: decide the mode once (task 1), then reuse it; static split from here on.
                if self._e21_mode is None:
                    self._e21_decide()
                k_t = self._e21_k
                self._e21_apply()
            else:
                k_t = self.args["free"]
                # E19: optional probe on a static run (k_t is NOT changed). Note: the probe draws batches
                # from the warm-up loader, so the random stream (and numbers) can differ slightly from a run without it.
                if self.args.get("profile_log", False):
                    self._log_profile_cmp(k_t)

            for param in self._network.parameters():
                param.requires_grad = False
            self._network.backbone.unfreeze_lora([self._cur_task], k_t)
            for param in self._network.simple_fc.parameters():
                param.requires_grad = True
            # Task-specific projection TP_t (newest mapping layer) must stay
            # trainable; it was created before the freeze-all above.
            for param in self._network.fc.mapping_layer[-1].parameters():
                param.requires_grad = True
            # Per-task gates for this task are trainable when micro-gating is on. The backbone flag equals
            # args["use_gating"] (set in configure_split) unless E21 switched gates off for mode B.
            use_gate_now = bool(getattr(self._bb(), "use_gating", False))
            if use_gate_now and len(self._network.backbone.per_task_gates) > 0:
                for param in self._network.backbone.per_task_gates[-1].parameters():
                    param.requires_grad = True
            self._network.to(self._device)
            if self.regod:
                self._regod_begin_task()
            if self.trace_lambda > 0:
                self._trace_stats()
            # Soft-k: held-out gates get their own optimizer and are left out of the main SGD.
            self._softk = None
            main_params = self._network.parameters()
            if self.gate_learn == "heldout":
                if use_gate_now and len(self._bb().gate_ho_blocks) > 0:
                    self._softk = self._softk_setup()
                    ho_ids = {id(p) for p in self._softk["params"]}
                    main_params = [p for p in self._network.parameters() if id(p) not in ho_ids]
                else:
                    logging.info("[SOFTK] task {} | gate_learn = heldout but no gate applies (use_gating={}, "
                                 "gate_ho_blocks={}) -> plain training".format(
                                     self._cur_task, use_gate_now, self._bb().gate_ho_blocks))
            optimizer = optim.SGD(
                main_params,
                lr=self.args["lrate"],
                momentum=0.9,
                weight_decay=self.args["weight_decay"],
            )  # 1e-5
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args['init_epoch'],
                                                             eta_min=self.args['min_lr'])
            self._update_representation(train_loader, test_loader, optimizer, scheduler)
            if use_gate_now:
                self._log_softk(self._softk)
            self._softk = None
            if self.trace_lambda > 0:
                self._trace_report(test_loader)
            if use_gate_now:
                self._log_gates(k_t)
            if self.args.get("lora_init_shared", False) or self.args.get("ema_shallow_frozen", False):
                self._log_f12(k_t)
            if self.args.get("ema_gate_mix", False) and use_gate_now:
                self._log_ema_gate()
            result3 = self._compute_accuracy_EMA_Task(self._network, test_loader,Top=3)
            self.all_ema3.append(result3['top1_accuracy'])
            if self.regod:
                self._regod_end_task(test_loader)

    # ------------------------------------------------------------------
    # E21-gap (direction 3, fix_baseline.md section 8)
    # ------------------------------------------------------------------
    def _bb(self):
        """Backbone, unwrapping DataParallel."""
        return self._network.module.backbone if hasattr(self._network, "module") else self._network.backbone

    def _e21_apply(self):
        """Set gates / F4 for the chosen mode: A = gates + F4 (as in the config), B = no gates (Reproduce)."""
        on = (self._e21_mode == "A")
        bb = self._bb()
        bb.use_gating = bool(on and self.args.get("use_gating", False))
        bb.ema_gate_mix = bool(bb.use_gating and self.args.get("ema_gate_mix", False))

    def _e21_decide(self):
        """Run the held-out gap probe (unless forced) and fix the mode for the whole sequence."""
        force = self.args.get("e21_force", None)
        if force is not None:
            force = str(force).upper()
            if force not in ("A", "B"):
                raise ValueError("e21_force must be None, 'A' or 'B', got {!r}".format(force))
        gap = None
        tau = self.args.get("gap_tau", None)
        if force is None or self.args.get("e21_probe_always", False):
            # E21 v2 (fix_baseline.md 9.1): average the gap over probe_folds disjoint held-out folds.
            # probe_folds = 1 is exactly v1 (fold 0 = the v1 held-out split, same log line).
            n_folds = max(1, min(int(self.args.get("probe_folds", 1)), self._probe_nfold()))
            gaps = []
            for r in range(n_folds):
                g_r, info = self._probe_gap(r)
                gaps.append(g_r)
                logging.info(
                    "[GAP] task {} | n_train={} n_hold={} | epochs={} | acc_train={:.2f} acc_hold={:.2f} | "
                    "gap={:.2f} | tau={}{}".format(
                        self._cur_task, info["n_train"], info["n_hold"], info["epochs"],
                        info["acc_train"], info["acc_hold"], g_r, tau,
                        "" if n_folds == 1 else " | fold {}/{}".format(r, n_folds)))
            gap = float(np.mean(gaps))
            if n_folds > 1:
                logging.info("[GAPAVG] task {} | folds={} | gap_mean={:.2f} | gap_std={:.2f} | gaps=[{}] | tau={}".format(
                    self._cur_task, n_folds, gap, float(np.std(gaps)),
                    ", ".join("{:.2f}".format(v) for v in gaps), tau))
            if self.args.get("e21_stop_after_probe", False):
                logging.info("[E21] stop after probe (e21_stop_after_probe = True)")
                raise SystemExit(0)
        if force is not None:
            mode = force
        else:
            if tau is None:
                raise ValueError("E21-gap needs gap_tau (or e21_force)")
            mode = "B" if gap > float(tau) else "A"
        self._e21_mode = mode
        self._e21_k = int(self.args.get("e21_k_low", 7) if mode == "A" else self.args.get("e21_k_high", 9))
        logging.info("[E21] task {} | mode={} | k={} | gating={} | gap={} | tau={} | forced={}".format(
            self._cur_task, mode, self._e21_k, bool(mode == "A" and self.args.get("use_gating", False)),
            "-" if gap is None else "{:.2f}".format(gap), tau, force))

    def _probe_nfold(self):
        """Number of folds the task-1 train data is partitioned into (default round(1 / probe_holdout) = 5)."""
        frac = float(self.args.get("probe_holdout", 0.2))
        return max(1, int(self.args.get("probe_nfold", int(round(1.0 / frac)) if frac > 0 else 5)))

    def _heldout_split(self, labels, fold=0, frac=None):
        """Train / held-out indices for one fold, stratified by class, with a private RNG (np.random is not
        touched). Per class the shuffled indices are cut into probe_nfold parts: part 0 has the v1 size
        max(1, round(probe_holdout * n_c)) (so fold 0 == the v1 split), the rest is split evenly into parts
        1 .. probe_nfold - 1. Every class keeps at least one training image."""
        rs = np.random.RandomState(int(self.args["seed"]) + 1000 + int(self._cur_task))
        frac = float(self.args.get("probe_holdout", 0.2)) if frac is None else float(frac)
        n_fold = self._probe_nfold()
        tr, ho = [], []
        labels = np.asarray(labels)
        for c in np.unique(labels):
            idx = np.where(labels == c)[0]
            rs.shuffle(idx)
            n = len(idx)
            n0 = max(1, int(round(frac * n)))
            if n0 >= n:                   # keep at least one training image per class
                n0 = n - 1
            if fold == 0:
                h = idx[:n0]
            else:
                parts = np.array_split(idx[n0:], max(1, n_fold - 1))
                h = parts[fold - 1] if fold - 1 < len(parts) else idx[:0]
                if len(h) == 0 and n >= 2:
                    h = idx[-1:]          # too few images for this fold: hold out one, train on the rest
            hs = set(h.tolist())
            ho.extend(h.tolist())
            tr.extend([i for i in idx.tolist() if i not in hs])
        return np.array(sorted(tr), dtype=np.int64), np.array(sorted(ho), dtype=np.int64)

    def _snapshot(self):
        """Everything the probe may change: parameters / buffers, requires_grad, gate flags, RNG, train mode."""
        import random
        net = self._network
        bb = self._bb()
        return {
            "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            "grad": [p.requires_grad for p in net.parameters()],
            "use_gating": bb.use_gating,
            "ema_gate_mix": bb.ema_gate_mix,
            "rng": (torch.get_rng_state(),
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    np.random.get_state(), random.getstate()),
            "training": net.training,
        }

    def _restore(self, snap):
        import random
        net = self._network
        net.load_state_dict(snap["state"])
        for p, g in zip(net.parameters(), snap["grad"]):
            p.requires_grad = g
            p.grad = None                      # drop gradients left by the probe
        bb = self._bb()
        bb.use_gating = snap["use_gating"]
        bb.ema_gate_mix = snap["ema_gate_mix"]
        t, c, n, r = snap["rng"]
        torch.set_rng_state(t)
        if c is not None:
            torch.cuda.set_rng_state_all(c)
        np.random.set_state(n)
        random.setstate(r)
        net.train(snap["training"])

    def _probe_gap(self, fold=0):
        """Short training of the current task in mode-B configuration (k = e21_k_high, no gates) on part of
        its train data; accuracy of the current task head (local labels) on that part and on the held-out
        part. Everything is restored afterwards. Returns (gap, info)."""
        from torch.utils.data import Subset
        snap = self._snapshot()
        try:
            cls = np.arange(self._known_classes, self._total_classes)
            ds_tr = self.data_manager.get_dataset(cls, source="train", mode="train")
            ds_ev = self.data_manager.get_dataset(cls, source="train", mode="test")
            tr_idx, ho_idx = self._heldout_split(ds_tr.labels, fold)
            bs = self.args["batch_size"]
            g = torch.Generator()
            g.manual_seed(int(self.args["seed"]) + 2000 + int(self._cur_task) + 7919 * int(fold))
            ld_tr = DataLoader(Subset(ds_tr, tr_idx), batch_size=bs, shuffle=True,
                               num_workers=num_workers, generator=g)
            ld_tr_ev = DataLoader(Subset(ds_ev, tr_idx), batch_size=bs, shuffle=False, num_workers=num_workers)
            ld_ho = DataLoader(Subset(ds_ev, ho_idx), batch_size=bs, shuffle=False, num_workers=num_workers)

            net = self._network
            bb = self._bb()
            bb.use_gating = False                  # mode-B configuration
            bb.ema_gate_mix = False
            k_hi = int(self.args.get("e21_k_high", 9))
            for p in net.parameters():
                p.requires_grad = False
            # Open the task LoRA on blocks [k_hi, depth) directly: bb.unfreeze_lora would also write
            # k_history / select_per_task / select, which the probe must not change.
            for blk in bb.blocks[k_hi:]:
                blk.unfreeze_lora([self._cur_task])
            for p in net.simple_fc.parameters():
                p.requires_grad = True
            for p in net.fc.mapping_layer[-1].parameters():
                p.requires_grad = True
            net.to(self._device)
            optimizer = optim.SGD([p for p in net.parameters() if p.requires_grad], lr=self.args["lrate"],
                                  momentum=0.9, weight_decay=self.args["weight_decay"])
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args["epochs"],
                                                             eta_min=self.args["min_lr"])
            n_ep = int(self.args.get("probe_epochs", 5))
            for _ in range(n_ep):
                net.train()
                for _, inputs, targets in ld_tr:
                    inputs = inputs.to(self._device)
                    fake_targets = targets.to(self._device) - self._known_classes
                    outputs = net(inputs, self._cur_task, Train=True)
                    loss = F.cross_entropy(outputs["logits"], fake_targets) + F.cross_entropy(
                        net.simple_fc(outputs["feature"], fake_targets)["logits"], fake_targets)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                scheduler.step()                   # no backbone.EMA() in the probe
            acc_tr = self._probe_acc(ld_tr_ev)
            acc_ho = self._probe_acc(ld_ho)
            info = {"n_train": int(len(tr_idx)), "n_hold": int(len(ho_idx)), "epochs": n_ep,
                    "acc_train": acc_tr, "acc_hold": acc_ho}
            return acc_tr - acc_ho, info
        finally:
            self._restore(snap)

    def _probe_acc(self, loader):
        net = self._network
        net.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for _, inputs, targets in loader:
                inputs = inputs.to(self._device)
                fake_targets = targets.to(self._device) - self._known_classes
                pred = net(inputs, self._cur_task, Train=True)["logits"].argmax(dim=1)
                correct += int((pred == fake_targets).sum().item())
                total += int(len(targets))
        return 100.0 * correct / max(total, 1)

    def _profile_split(self, ref):
        """Run the warm-up profiler with reference `ref` and map it to (fisher, k_t, info)."""
        from utils.dynamic_split import profile_layer_shift, decide_split_k
        fisher = profile_layer_shift(
            self._network, self.train_loader_warm, self._device,
            self._cur_task, self._known_classes,
            warmup_batches=self.args.get("warmup_batches", 10),
            reference=ref,
        )
        tau_key = "shift_tau_shared" if ref == "shared" else "shift_tau"
        k_t, kinfo = decide_split_k(
            fisher,
            K_coarse=self.args.get("K_coarse", self.args.get("free", 9)),
            K_floor=self.args.get("K_floor", 6),
            k_min=self.args.get("split_k_min", self.args.get("K_floor", 6)),
            tau=self.args.get(tau_key, self.args.get("shift_tau", 1.15)),
            gamma=self.args.get("shift_gamma", 6.0),
            efficiency_lambda=self.args.get("efficiency_lambda", 0.0),
        )
        return fisher, k_t, kinfo

    def _log_profile_cmp(self, k_used):
        """E19: log the shallow-shift score of BOTH references for this task (k_t used is not changed).
        One line: [PROFILE] task t | k_used | shared: score, k | current: score, k. Errors are caught."""
        try:
            parts = []
            for ref in ("shared", "current"):
                _, k_r, info_r = self._profile_split(ref)
                parts.append("{}: shift={:.3f} k={}".format(ref, float(info_r.get("shallow_shift", 0.0)), k_r))
            logging.info("[PROFILE] task {} | k_used={} | {}".format(self._cur_task, int(k_used), " | ".join(parts)))
        except Exception as e:
            logging.info("[PROFILE] task {} | log failed: {}".format(self._cur_task, e))

    def _log_ema_gate(self):
        """F4: log the mean gate alpha_bar (weight of LoRA 0) used by the coarse pass on each block."""
        try:
            bb = self._network.module.backbone if hasattr(self._network, "module") else self._network.backbone
            if not getattr(bb, "ema_gate_mix", False):
                return
            first = bb.K_coarse if bb.dynamic_split else bb.select
            w = bb.ema_gate_weights(first_block=first)
            al = ["-" if g is None else round(float(g[0]), 3) for g in w]
            logging.info("[EMAGATE] task {} | from block {} | alpha_bar={}".format(self._cur_task, first, al))
        except Exception as e:
            logging.info("[EMAGATE] task {} | log failed: {}".format(self._cur_task, e))

    def _log_f12(self, k_t):
        """F1 / F2 check: after training task t, the LoRA of t on blocks < k_t and the EMA adapter on the
        shared trunk (blocks < K_coarse) must still equal LoRA 0. Logging only; errors are caught.
        Expected values: F1 on -> dev_task = 0; F2 on -> dev_ema = 0 (up to float error)."""
        try:
            bb = self._network.module.backbone if hasattr(self._network, "module") else self._network.backbone
            dev = bb.shared_trunk_deviation(self._cur_task, k_t)
            if dev is None:
                return
            logging.info(
                "[F12] task {} | k_t={} | lora_init_shared={} ema_shallow_frozen={} | "
                "max|LoRA_t-LoRA_0| block<k_t={:.3e} | max|EMA-LoRA_0| block<{}={:.3e}".format(
                    self._cur_task, int(k_t), bool(getattr(bb, "lora_init_shared", False)),
                    bool(getattr(bb, "ema_shallow_frozen", False)), dev[0], bb.K_coarse, dev[1]))
        except Exception as e:
            logging.info("[F12] task {} | log failed: {}".format(self._cur_task, e))

    def _log_gates(self, k_t):
        """E16: log the learned micro gates of the task just trained (old tasks' gates are frozen).
        One line per task:  [GATE] task t | k_t | gate_min_block | beta_min | applied blocks |
        alpha per block (Shared LoRA weight; beta = 1 - alpha) | mean alpha on the trained blocks
        (idx >= k_t) and on the frozen blocks that still use a gate (gate_min_block <= idx < k_t).
        Logging only: any error is caught so it can never stop a run."""
        try:
            bb = self._network.module.backbone if hasattr(self._network, "module") else self._network.backbone
            w = bb.get_task_gate_weights(self._cur_task)
            if not w:
                return
            k_t = int(k_t)
            alphas = [a for a, _, _ in w]
            applied = [i for i, (_, _, on) in enumerate(w) if on]
            tr = [alphas[i] for i in applied if i >= k_t]
            fz = [alphas[i] for i in applied if i < k_t]
            mean = lambda v: "{:.3f}".format(sum(v) / len(v)) if v else "-"
            logging.info(
                "[GATE] task {} | k_t={} | gate_min_block={} | gate_scope={} | beta_min={} | applied={} | "
                "alpha={} | mean_alpha trained(>=k_t)={} frozen(<k_t)={}".format(
                    self._cur_task, k_t, getattr(bb, "gate_min_block", 0), getattr(bb, "gate_scope", "global"),
                    self.args.get("gate_beta_min", 0.0),
                    "{}-{}".format(applied[0], applied[-1]) if applied else "none",
                    [round(a, 3) for a in alphas], mean(tr), mean(fz)))
        except Exception as e:
            logging.info("[GATE] task {} | log failed: {}".format(self._cur_task, e))

    # ------------------------------------------------------------------
    # Soft-k (stage 1): per-task gates on gate_ho_blocks learned on held-out data
    # ------------------------------------------------------------------
    def _softk_setup(self):
        """Split the current task's train data into D_tr / D_ho (stratified, fold 0 of _heldout_split, private
        RNG), build the loaders and the gate optimizer. Held-out images use test-time transforms."""
        from torch.utils.data import Subset
        bb = self._bb()
        blocks = list(bb.gate_ho_blocks)
        params = bb.gate_params(self._cur_task, blocks)
        for p in params:
            p.requires_grad = True
        cls = np.arange(self._known_classes, self._total_classes)
        ds_tr = self.data_manager.get_dataset(cls, source="train", mode="train")
        ds_ev = self.data_manager.get_dataset(cls, source="train", mode="test")
        frac = float(self.args.get("gate_ho_frac", self.args.get("probe_holdout", 0.2)))
        tr_idx, ho_idx = self._heldout_split(ds_tr.labels, fold=0, frac=frac)
        bs = self.args["batch_size"]
        seed = int(self.args["seed"]) + 3000 + int(self._cur_task)
        g_tr = torch.Generator()
        g_tr.manual_seed(seed)
        g_ho = torch.Generator()
        g_ho.manual_seed(seed + 1)
        ld_tr = DataLoader(Subset(ds_tr, tr_idx), batch_size=bs, shuffle=True,
                           num_workers=num_workers, generator=g_tr)
        ld_ho = DataLoader(Subset(ds_ev, ho_idx), batch_size=bs, shuffle=True,
                           num_workers=num_workers, generator=g_ho)
        ld_ho_eval = DataLoader(Subset(ds_ev, ho_idx), batch_size=bs, shuffle=False, num_workers=num_workers)
        lr = float(self.args.get("gate_ho_lr", 0.05))
        opt_name = str(self.args.get("gate_ho_opt", "adam")).lower()
        if opt_name == "adam":
            gate_opt = optim.Adam(params, lr=lr)
        elif opt_name == "sgd":
            gate_opt = optim.SGD(params, lr=lr, momentum=0.9)
        else:
            raise ValueError("gate_ho_opt must be 'adam' or 'sgd', got {!r}".format(opt_name))
        E = max(1, int(self.args["epochs"]))
        n_ep = max(1, min(int(self.args.get("gate_ho_epochs", 10)), E))
        every = max(1, int(self.args.get("gate_ho_every", 2)))
        loss_kind = str(self.args.get("gate_ho_loss", "full")).lower()
        if loss_kind not in ("full", "etf"):
            raise ValueError("gate_ho_loss must be 'full' or 'etf', got {!r}".format(loss_kind))
        logging.info("[SOFTK] task {} | setup | blocks={} | n_tr={} n_ho={} | phase1_epochs={}/{} | every={} | "
                     "opt={} lr={} loss={} | beta0={}".format(
                         self._cur_task, blocks, len(tr_idx), len(ho_idx), n_ep, E, every, opt_name, lr, loss_kind,
                         [round(1.0 - float(bb.per_task_gates[self._cur_task][i].weights()[0]), 3) for i in blocks]))
        return {"blocks": blocks, "params": params, "opt": gate_opt, "ld_tr": ld_tr, "ld_ho": ld_ho,
                "ld_ho_eval": ld_ho_eval, "it": None, "epochs": n_ep, "every": every,
                "n_tr": int(len(tr_idx)), "n_ho": int(len(ho_idx)), "steps": 0, "loss_sum": 0.0,
                "acc_start": None, "acc_end": None, "loss": loss_kind, "gnorm_sum": 0.0}

    def _next_ho_batch(self, sk):
        if sk["it"] is None:
            sk["it"] = iter(sk["ld_ho"])
        try:
            return next(sk["it"])
        except StopIteration:
            sk["it"] = iter(sk["ld_ho"])
            return next(sk["it"])

    def _gate_step(self, sk):
        """One update of the held-out gates on one D_ho batch (same loss as training: ETF CE + ArcFace CE).
        Gradients are taken w.r.t. the gate logits only (torch.autograd.grad), so no other .grad is touched."""
        _, inputs, targets = self._next_ho_batch(sk)
        inputs, targets = inputs.to(self._device), targets.to(self._device)
        fake_targets = targets - self._known_classes
        outputs = self._network(inputs, self._cur_task, Train=True)
        loss = F.cross_entropy(outputs["logits"], fake_targets)
        if sk["loss"] == "full":   # "etf" = ETF CE only (no ArcFace margin term)
            loss = loss + F.cross_entropy(
                self._network.simple_fc(outputs["feature"], fake_targets)["logits"], fake_targets)
        grads = torch.autograd.grad(loss, sk["params"], allow_unused=True)
        sk["gnorm_sum"] += float(sum(g.detach().abs().sum() for g in grads if g is not None)) / max(len(sk["params"]), 1)
        sk["opt"].zero_grad()
        for p, g in zip(sk["params"], grads):
            p.grad = None if g is None else g.detach()
        sk["opt"].step()
        for p in sk["params"]:
            p.grad = None
        sk["steps"] += 1
        sk["loss_sum"] += float(loss.item())

    def _softk_finish(self, sk):
        """End of phase 1: freeze the held-out gates and measure held-out accuracy again."""
        for p in sk["params"]:
            p.requires_grad = False
        sk["acc_end"] = self._probe_acc(sk["ld_ho_eval"])
        self._network.train()

    def _log_softk(self, sk):
        """[SOFTK] summary line for every gated task: beta per gated block, soft depth over the blocks between the
        split point and 9 (7 + alpha_7 + alpha_8 when k = 7), and, with held-out gates, the phase-1 statistics."""
        try:
            bb = self._bb()
            t = self._cur_task
            w = bb.get_task_gate_weights(t)
            betas = {i: round(1.0 - a, 3) for i, (a, _, on) in enumerate(w) if on}
            lo = int(bb.select)
            # A block without an applied gate runs its task LoRA alone (alpha = 0).
            k_soft = (lo + sum(a for i, (a, _, on) in enumerate(w) if lo <= i < 9 and on)) if lo < 9 else None
            msg = "[SOFTK] task {} | gate_learn={} | beta={} | k_soft={}".format(
                t, self.gate_learn, betas, "-" if k_soft is None else "{:.3f}".format(k_soft))
            if sk is not None:
                msg += " | ho_blocks={} | steps={} | ho_loss={:.3f} | ho_acc start={:.2f} end={} | n_tr={} n_ho={}".format(
                    sk["blocks"], sk["steps"], sk["loss_sum"] / max(sk["steps"], 1), sk["acc_start"],
                    "-" if sk["acc_end"] is None else "{:.2f}".format(sk["acc_end"]), sk["n_tr"], sk["n_ho"])
                msg += " | gnorm={:.3e} | loss={}".format(sk["gnorm_sum"] / max(sk["steps"], 1), sk["loss"])
            logging.info(msg)
        except Exception as e:
            logging.info("[SOFTK] task {} | log failed: {}".format(self._cur_task, e))

    # ------------------------------------------------------------------
    # TRACE: trunk-anchored replay for cross-task exposure
    # ------------------------------------------------------------------
    def _net(self):
        return self._network.module if hasattr(self._network, "module") else self._network

    def _trace_depth(self):
        """Depth of the frozen shared trunk = the static split point k (TRACE needs split_strategy fixed)."""
        if self.split_strategy != "fixed":
            raise ValueError("TRACE needs split_strategy = 'fixed', got {!r}".format(self.split_strategy))
        return int(self.args["free"])

    def _trace_stats(self):
        """Per-class mean (and std) of the trunk [CLS] token and of the mean patch token for the classes of the
        current task, on its train images with test-time transforms. The trunk is frozen after task 0, so
        these statistics stay exact for the rest of the sequence."""
        net, bb, dev = self._net(), self._bb(), self._device
        depth = self._trace_depth()
        a, b = int(self._known_classes), int(self._total_classes)
        ds = self.data_manager.get_dataset(np.arange(a, b), source="train", mode="test")
        ld = DataLoader(ds, batch_size=self.args["batch_size"], shuffle=False, num_workers=num_workers)
        d = int(bb.embed_dim)
        s1 = torch.zeros(b - a, 2, d, device=dev, dtype=torch.float64)
        s2 = torch.zeros_like(s1)
        cnt = torch.zeros(b - a, device=dev, dtype=torch.float64)
        was = net.training
        net.eval()
        with torch.no_grad():
            for _, x, y in ld:
                x = x.to(dev)
                y = (y.to(dev) - a).long()
                H = bb.forward_trunk(x, depth)
                f = torch.stack([H[:, 0], H[:, 1:].mean(dim=1)], dim=1).double()
                s1.index_add_(0, y, f)
                s2.index_add_(0, y, f * f)
                cnt.index_add_(0, y, torch.ones_like(y, dtype=torch.float64))
        net.train(was)
        cnt = cnt.clamp_min(1.0)[:, None, None]
        mu = (s1 / cnt).float()
        sd = (s2 / cnt - (s1 / cnt) ** 2).clamp_min(1e-6).sqrt().float()
        M = torch.zeros(b, 2, d, device=dev)
        S = torch.ones(b, 2, d, device=dev)
        if self._trace_M is not None:
            n_old = min(self._trace_M.shape[0], a)
            M[:n_old] = self._trace_M[:n_old]
            S[:n_old] = self._trace_S[:n_old]
        M[a:b] = mu
        S[a:b] = sd
        self._trace_M, self._trace_S = M, S
        while len(self._trace_tasks) <= self._cur_task:
            self._trace_tasks.append(None)
        self._trace_tasks[self._cur_task] = (a, b)
        logging.info("[TRACE] task {} | stats | classes {}-{} | depth {} | images {} | mean|mu_cls|={:.3f} mean|mu_pat|={:.3f}".format(
            self._cur_task, a, b - 1, depth, int(cnt.sum().item()) if cnt.numel() else 0,
            float(mu[:, 0].norm(dim=1).mean()), float(mu[:, 1].norm(dim=1).mean())))

    def _trace_translate(self, H, y_from, y_to):
        """Move trunk tokens H of classes y_from to the statistics of classes y_to: the [CLS] token and every
        patch token are shifted by the difference of class means (trace_std: also rescaled by the std ratio)."""
        M, S = self._trace_M, self._trace_S
        Ht = H.clone()
        if bool(self.args.get("trace_std", False)):
            r = S[y_to] / S[y_from]                                     # B, 2, d
            Ht[:, 0] = M[y_to][:, 0] + (H[:, 0] - M[y_from][:, 0]) * r[:, 0]
            Ht[:, 1:] = M[y_to][:, 1].unsqueeze(1) + (H[:, 1:] - M[y_from][:, 1].unsqueeze(1)) * r[:, 1].unsqueeze(1)
        else:
            dm = M[y_to] - M[y_from]
            Ht[:, 0] = H[:, 0] + dm[:, 0]
            Ht[:, 1:] = H[:, 1:] + dm[:, 1].unsqueeze(1)
        return Ht

    def _trace_true_logit(self, Ht, c, tasks):
        """Logit of the own (frozen) head for class c of each pseudo sample; no gradient."""
        net = self._net()
        out = torch.zeros(Ht.shape[0], device=Ht.device)
        with torch.no_grad():
            for j in tasks:
                a, b = self._trace_tasks[j]
                idx = ((c >= a) & (c < b)).nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                lg = net.logits_from_trunk(Ht[idx], j)
                out[idx] = lg.gather(1, (c[idx] - a).unsqueeze(1)).squeeze(1)
        return out

    def _trace_loss(self, inputs, targets, logits, fake_targets):
        """L_old (the new head must not claim translated old-class samples) + L_new (the new head must beat
        R sampled old heads on its own images). Only the current task's parameters receive gradient."""
        net, bb, dev = self._net(), self._bb(), self._device
        t = int(self._cur_task)
        depth = self._trace_depth()
        if int(bb.select) != depth:
            raise RuntimeError("TRACE: backbone.select = {} differs from trunk depth {}".format(bb.select, depth))
        m = float(self.args.get("trace_margin", 1.0))
        R = max(1, min(int(self.args.get("trace_R", 2)), t))
        sel = torch.randperm(t)[:R].tolist()
        old_cls = torch.cat([torch.arange(*self._trace_tasks[j]) for j in sel]).to(dev)
        with torch.no_grad():
            H = bb.forward_trunk(inputs, depth)
        c = old_cls[torch.randint(len(old_cls), (H.shape[0],), device=dev)]
        Ht = self._trace_translate(H, targets.long(), c)
        s_new = net.logits_from_trunk(Ht, t)                              # gradient -> task t
        s_true = self._trace_true_logit(Ht, c, sel)
        l_old = F.softplus(torch.logsumexp(s_new, dim=1) - s_true + m).mean()
        steal = float((s_new.detach().max(dim=1).values > s_true).float().mean())
        l_new = torch.zeros((), device=dev)
        win = float("nan")
        if bool(self.args.get("trace_new", True)):
            with torch.no_grad():
                lse_old, max_old = None, None
                for j in sel:
                    lg = net.logits_from_trunk(H, j)
                    l1, m1 = torch.logsumexp(lg, dim=1), lg.max(dim=1).values
                    lse_old = l1 if lse_old is None else torch.maximum(lse_old, l1)
                    max_old = m1 if max_old is None else torch.maximum(max_old, m1)
            s_own = logits.gather(1, fake_targets.unsqueeze(1)).squeeze(1)   # main forward, gradient -> task t
            l_new = F.softplus(lse_old - s_own + m).mean()
            win = float((s_own.detach() > max_old).float().mean())
        acc = self._trace_acc
        if acc is not None:
            acc["old"] += float(l_old.detach())
            acc["new"] += float(l_new.detach())
            acc["steal"] += steal
            acc["win"] += 0.0 if win != win else win
            acc["n"] += 1
        return l_old + l_new

    def _trace_report(self, test_loader):
        """[TRACE] training summary of the task, and [TRFID] (analysis only, test data, no training effect):
        per old task, the share of its real test images the newest head steals (max logit above the own head's
        logit of the true class) and the same share for pseudo samples translated from the newest task's test
        images. Close values support the translation assumption."""
        acc, t = self._trace_acc, int(self._cur_task)
        if acc is not None and acc["n"] > 0:
            n = acc["n"]
            logging.info("[TRACE] task {} | train | L_old={:.4f} L_new={:.4f} | pseudo_steal={:.3f} new_win={:.3f} | steps={} | "
                         "lambda={} m={} R={} std={} new={}".format(
                             t, acc["old"] / n, acc["new"] / n, acc["steal"] / n, acc["win"] / n, n,
                             self.trace_lambda, self.args.get("trace_margin", 1.0), self.args.get("trace_R", 2),
                             bool(self.args.get("trace_std", False)), bool(self.args.get("trace_new", True))))
        if not bool(self.args.get("trace_fid", True)) or t < 1:
            return
        try:
            net, bb, dev = self._net(), self._bb(), self._device
            depth = self._trace_depth()
            cap = int(self.args.get("trace_fid_n", 1000))
            a_new, b_new = self._trace_tasks[t]
            Ho, yo, Hn, yn = [], [], [], []
            no, nn_ = 0, 0
            was = net.training
            net.eval()
            with torch.no_grad():
                for _, x, y in test_loader:
                    y = y.to(dev)
                    keep_o = y < a_new
                    keep_n = y >= a_new
                    if (keep_o.any() and no < cap) or (keep_n.any() and nn_ < cap):
                        H = bb.forward_trunk(x.to(dev), depth)
                        if keep_o.any() and no < cap:
                            Ho.append(H[keep_o]); yo.append(y[keep_o]); no += int(keep_o.sum())
                        if keep_n.any() and nn_ < cap:
                            Hn.append(H[keep_n]); yn.append(y[keep_n]); nn_ += int(keep_n.sum())
                    if no >= cap and nn_ >= cap:
                        break
                Ho, yo = torch.cat(Ho)[:cap], torch.cat(yo)[:cap].long()
                Hn, yn = torch.cat(Hn)[:cap], torch.cat(yn)[:cap].long()
                real, pseudo = [], []
                for j in range(t):
                    a, b = self._trace_tasks[j]
                    idx = ((yo >= a) & (yo < b)).nonzero(as_tuple=True)[0]
                    if idx.numel() > 0:
                        st = self._trace_true_logit(Ho[idx], yo[idx], [j])
                        sn = net.logits_from_trunk(Ho[idx], t).max(dim=1).values
                        real.append(float((sn > st).float().mean()))
                    else:
                        real.append(float("nan"))
                    c = torch.randint(a, b, (Hn.shape[0],), device=dev)
                    Ht = self._trace_translate(Hn, yn, c)
                    st = self._trace_true_logit(Ht, c, [j])
                    sn = net.logits_from_trunk(Ht, t).max(dim=1).values
                    pseudo.append(float((sn > st).float().mean()))
            net.train(was)
            fmt = lambda v: "[" + ", ".join("nan" if x != x else "{:.3f}".format(x) for x in v) + "]"
            mr = [x for x in real if x == x]
            logging.info("[TRFID] task {} | real={} | pseudo={} | mean real={:.3f} pseudo={:.3f} | n_old={} n_new={}".format(
                t, fmt(real), fmt(pseudo), sum(mr) / max(len(mr), 1), sum(pseudo) / max(len(pseudo), 1),
                int(Ho.shape[0]), int(Hn.shape[0])))
        except Exception as e:
            logging.info("[TRFID] task {} | failed: {}".format(t, e))

    # ------------------------------------------------------------------
    # ReGOD: within-task prediction from the task heads x task prediction from a calibrated router
    # on the Coarse (EMA) feature. Runs after each task, inside an RNG save / restore, so the
    # training of the base model (G0) is unchanged.
    # ------------------------------------------------------------------
    def _rng_get(self):
        import random
        return (torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                np.random.get_state(), random.getstate())

    def _rng_set(self, s):
        import random
        torch.set_rng_state(s[0])
        if s[1] is not None:
            torch.cuda.set_rng_state_all(s[1])
        np.random.set_state(s[2])
        random.setstate(s[3])

    def _regod_loader(self):
        """Train images of the current task with test-time transforms, fixed order, private generator."""
        a, b = int(self._known_classes), int(self._total_classes)
        ds = self.data_manager.get_dataset(np.arange(a, b), source="train", mode="test")
        g = torch.Generator()
        g.manual_seed(int(self.args["seed"]) + 5000 + int(self._cur_task))
        return DataLoader(ds, batch_size=self.args["batch_size"], shuffle=False, num_workers=num_workers, generator=g)

    def _regod_feats(self, loader, upto=None):
        """Coarse feature f(x) (shared trunk + EMA adapter + F4 mean gates) for every image of `loader`.
        upto = t leaves the gates of tasks >= t out of the F4 mean (the Coarse model before task t)."""
        net, bb, dev = self._net(), self._bb(), self._device
        old = bb.ema_gate_upto
        bb.ema_gate_upto = upto
        fs, ys = [], []
        try:
            net.eval()
            with torch.no_grad():
                for _, x, y in loader:
                    fs.append(net.forward_EMA(x.to(dev))["feature"].float())
                    ys.append(y.to(dev).long())
        finally:
            bb.ema_gate_upto = old
        return torch.cat(fs), torch.cat(ys)

    def _regod_begin_task(self):
        """Start of task t >= 1 (after add_task, before training): Coarse features of the task's train images
        under the previous Coarse model, for the drift compensation at the end of the task."""
        self._ca_old = None
        if str(self.args.get("ca_drift", "sdc")) != "sdc" or self._ca is None:
            return
        rng, was = self._rng_get(), self._net().training
        try:
            self._ca_old = self._regod_feats(self._regod_loader(), upto=int(self._cur_task))
        finally:
            self._rng_set(rng)
            self._net().train(was)

    def _regod_end_task(self, test_loader):
        rng, was = self._rng_get(), self._net().training
        try:
            self._regod_update_stats()
            self._regod_train_router()
            self._regod_eval(test_loader)
        except Exception:
            import traceback
            logging.info("[REGOD] task {} | failed:\n{}".format(self._cur_task, traceback.format_exc()))
        finally:
            self._ca_old = None
            self._rng_set(rng)
            self._net().train(was)

    def _regod_update_stats(self):
        """(1) SDC-style drift compensation of the old class means in Coarse space; (2) mean, per-class variance
        and the shared within-class scatter for the classes of the current task."""
        dev = self._device
        a, b = int(self._known_classes), int(self._total_classes)
        f_new, y = self._regod_feats(self._regod_loader())
        d = int(f_new.shape[1])
        ca = self._ca
        if ca is None:
            ca = {"mu": torch.zeros(0, d, device=dev), "var": torch.zeros(0, d, device=dev),
                  "S": torch.zeros(d, d, device=dev, dtype=torch.float64), "N": 0, "K": 0,
                  "W": None, "tasks": [], "drift": []}
        drift = float("nan")
        if self._ca_old is not None and a > 0 and ca["mu"].shape[0] >= a:
            f_old, y_old = self._ca_old
            if f_old.shape == f_new.shape and torch.equal(y_old, y):
                delta = f_new - f_old
                mu_old = ca["mu"][:a]
                d2 = torch.cdist(f_old, mu_old) ** 2                       # N x a
                sig2 = d2.median(dim=0).values.clamp_min(1e-8)              # a
                w = torch.exp(-d2 / (2.0 * sig2))
                shift = (w.t() @ delta) / w.sum(dim=0).clamp_min(1e-12).unsqueeze(1)
                ca["mu"] = torch.cat([mu_old + shift, ca["mu"][a:]])
                drift = float(shift.norm(dim=1).mean() / mu_old.norm(dim=1).mean().clamp_min(1e-12))
            else:
                logging.info("[REGOD] task {} | drift skipped: old / new feature sets differ".format(self._cur_task))
        mus, vs = [], []
        for c in range(a, b):
            fc = f_new[y == c]
            if fc.shape[0] == 0:
                mus.append(torch.zeros(d, device=dev))
                vs.append(torch.zeros(d, device=dev))
                continue
            m = fc.mean(dim=0)
            r = (fc - m).double()
            ca["S"] += r.t() @ r
            ca["N"] += int(fc.shape[0])
            ca["K"] += 1
            mus.append(m)
            vs.append(fc.var(dim=0, unbiased=False))
        ca["mu"] = torch.cat([ca["mu"][:a], torch.stack(mus)])
        ca["var"] = torch.cat([ca["var"][:a], torch.stack(vs)])
        ca["tasks"].append((a, b))
        ca["drift"].append(drift)
        self._ca = ca

    def _regod_train_router(self):
        """Unified cosine classifier W on pseudo features drawn from N(mu_c, Sigma) for every class seen."""
        ca, dev = self._ca, self._device
        C, d = ca["mu"].shape
        ns = int(self.args.get("ca_ns", 256))
        E = int(self.args.get("ca_epochs", 5))
        lr = float(self.args.get("ca_lr", 0.01))
        s = float(self.args.get("ca_scale", 20.0))
        bs = int(self.args.get("ca_bs", 256))
        shrink = float(self.args.get("ca_shrink", 0.01))
        kind = str(self.args.get("ca_cov", "shared"))
        g = torch.Generator(device=dev)
        g.manual_seed(int(self.args["seed"]) + 6000 + int(self._cur_task))
        if kind == "shared":
            Sig = ca["S"] / max(ca["N"] - ca["K"], 1)
            Sig = Sig + shrink * Sig.diagonal().mean().clamp_min(1e-12) * torch.eye(d, device=dev, dtype=Sig.dtype)
            L = torch.linalg.cholesky(Sig).float()
        elif kind != "diag":
            raise ValueError("ca_cov must be 'shared' or 'diag', got {!r}".format(kind))
        Z, Y = [], []
        for c in range(C):
            eps = torch.randn(ns, d, generator=g, device=dev)
            if kind == "shared":
                z = ca["mu"][c] + eps @ L.t()
            else:
                v = ca["var"][c]
                z = ca["mu"][c] + eps * (v + shrink * v.mean().clamp_min(1e-12)).sqrt()
            Z.append(z)
            Y.append(torch.full((ns,), c, device=dev, dtype=torch.long))
        Z, Y = torch.cat(Z), torch.cat(Y)
        W0 = F.normalize(ca["mu"], dim=1).clone()
        if ca["W"] is not None:
            W0[:ca["W"].shape[0]] = ca["W"]
        W = nn.Parameter(W0)
        opt = optim.SGD([W], lr=lr, momentum=0.9)
        with torch.enable_grad():
            for _ in range(E):
                perm = torch.randperm(Z.shape[0], generator=g, device=dev)
                for i in range(0, Z.shape[0], bs):
                    idx = perm[i:i + bs]
                    logits = s * F.linear(F.normalize(Z[idx], dim=1), F.normalize(W, dim=1))
                    loss = F.cross_entropy(logits, Y[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        ca["W"] = W.detach()
        with torch.no_grad():
            acc = float((F.linear(F.normalize(Z, dim=1), F.normalize(ca["W"], dim=1)).argmax(1) == Y).float().mean()) * 100
        logging.info("[REGOD] task {} | router | classes {} | ns {} | cov {} | shrink {} | epochs {} | pseudo_acc {:.2f} | drift_rel {}".format(
            self._cur_task, C, ns, kind, shrink, E, acc,
            "-" if ca["drift"][-1] != ca["drift"][-1] else "{:.4f}".format(ca["drift"][-1])))

    def _regod_eval(self, test_loader):
        """Accuracy on all classes seen so far of Coarse-CA, Refined-CA, All-CA (several gamma), and the task-
        prediction accuracy of three routers: the winning head of GOD All, raw Coarse logits, and P_CA."""
        ca, net, dev = self._ca, self._net(), self._device
        tasks = ca["tasks"]
        T = len(tasks)
        C = tasks[-1][1]
        task_of = torch.zeros(C, dtype=torch.long, device=dev)
        for i, (a, b) in enumerate(tasks):
            task_of[a:b] = i
        gammas = [float(v) for v in self.args.get("ca_gammas", [0.5, 1.0, 2.0])]
        s = float(self.args.get("ca_scale", 20.0))
        topk = int(self.args.get("ca_topk", 3))
        Wn = F.normalize(ca["W"], dim=1)
        hits = {"coarse_ca": 0, "refined_ca": 0, "all_chk": 0, "tp_all": 0, "tp_coarse": 0, "tp_ca": 0}
        for gm in gammas:
            hits["all_ca" if gm == 1.0 else "all_ca_g{:g}".format(gm)] = 0
        n = 0
        net.eval()
        with torch.no_grad():
            for _, x, y in test_loader:
                x, y = x.to(dev), y.to(dev).long()
                B = y.shape[0]
                res = net.forward_EMA(x)
                q = torch.softmax(s * F.linear(F.normalize(res["feature"].float(), dim=1), Wn), dim=1)
                P = torch.stack([q[:, a:b].sum(dim=1) for a, b in tasks], dim=1).clamp_min(1e-12)
                logP = P.log()
                heads = net.forward_all_heads(x)
                wp = [torch.log_softmax(h[:, :b - a].float(), dim=1) for h, (a, b) in zip(heads, tasks)]
                yt = task_of[y]
                hits["coarse_ca"] += int((q.argmax(dim=1) == y).sum())
                sc1 = None
                for gm in gammas:
                    sc = torch.cat([wp[i] + gm * logP[:, i:i + 1] for i in range(T)], dim=1)
                    hits["all_ca" if gm == 1.0 else "all_ca_g{:g}".format(gm)] += int((sc.argmax(dim=1) == y).sum())
                    if gm == 1.0:
                        sc1 = sc
                if sc1 is None:
                    sc1 = torch.cat([wp[i] + logP[:, i:i + 1] for i in range(T)], dim=1)
                topc = q.topk(min(topk, q.shape[1]), dim=1).indices
                sel = torch.zeros(B, T, dtype=torch.bool, device=dev)
                sel.scatter_(1, task_of[topc], True)
                sc_ref = sc1.masked_fill(~sel[:, task_of], float("-inf"))
                hits["refined_ca"] += int((sc_ref.argmax(dim=1) == y).sum())
                raw_all = torch.cat(heads, dim=1)
                hits["all_chk"] += int((raw_all.argmax(dim=1) == y).sum())
                hits["tp_all"] += int((task_of[raw_all.argmax(dim=1).clamp_max(C - 1)] == yt).sum())
                hits["tp_coarse"] += int((task_of[res["logits"].argmax(dim=1).clamp_max(C - 1)] == yt).sum())
                hits["tp_ca"] += int((P.argmax(dim=1) == yt).sum())
                n += B
        acc = {k: 100.0 * v / max(n, 1) for k, v in hits.items()}
        for k, v in acc.items():
            self._regod_hist.setdefault(k, []).append(round(v, 2))
        others = " ".join("{}={:.2f}".format(k, acc[k]) for k in acc if k.startswith("all_ca_g"))
        logging.info("[REGOD] task {} | all_ca={:.2f} | {} | refined_ca={:.2f} | coarse_ca={:.2f} | all_chk={:.2f} | n={}".format(
            self._cur_task, acc.get("all_ca", float("nan")), others, acc["refined_ca"], acc["coarse_ca"], acc["all_chk"], n))
        logging.info("[REGODTP] task {} | tp_all={:.2f} tp_coarse={:.2f} tp_ca={:.2f}".format(
            self._cur_task, acc["tp_all"], acc["tp_coarse"], acc["tp_ca"]))
        for k, h in self._regod_hist.items():
            logging.info("[REGOD] {} curve: {} | avg={:.2f}".format(k, h, sum(h) / len(h)))

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        prog_bar = tqdm(range(self.args["init_epoch"]))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                outputs = self._network(inputs,self._cur_task,Train=True)
                classlogits = self._network.simple_fc(outputs["feature"],targets)["logits"]
                logits = outputs["logits"]
                loss_etf = F.cross_entropy(logits, targets)
                loss_ac = F.cross_entropy(classlogits, targets)
                loss = loss_etf + loss_ac
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)
            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self._cur_task,
                epoch + 1,
                self.args["init_epoch"],
                losses / len(train_loader),
                train_acc,
            )

            prog_bar.set_description(info)
            logging.info(info)

    def _ema_alpha(self):
        """H4-2 (fix_baseline.md 11): EMA momentum used for the current task.
        'fixed'     -> args['alpha'] (original behaviour, same object, nothing logged).
        'task_mean' -> new-task weight w = min(1, c / n), n = tasks seen incl. the current one,
                       per-epoch alpha = min(args['alpha'], (1 - w) ** (1 / E)), E = args['epochs'].
        """
        a = self.args["alpha"]
        sched = str(self.args.get("ema_schedule", "fixed"))
        if sched == "fixed":
            return a
        if sched != "task_mean":
            raise ValueError("unknown ema_schedule: {}".format(sched))
        E = max(1, int(self.args["epochs"]))
        n = int(self._cur_task) + 1
        c = float(self.args.get("ema_task_c", 1.0))
        w = min(1.0, c / n)
        a_t = 0.0 if w >= 1.0 else (1.0 - w) ** (1.0 / E)
        return min(float(a), a_t)

    def _update_representation(self, train_loader, test_loader, optimizer, scheduler):

        ema_alpha = self._ema_alpha()
        if str(self.args.get("ema_schedule", "fixed")) != "fixed":
            E = max(1, int(self.args["epochs"]))
            logging.info("[EMASCHED] task {} | schedule={} | n_tasks={} | c={} | alpha={:.5f} | w_new={:.3f}".format(
                self._cur_task, self.args.get("ema_schedule"), int(self._cur_task) + 1,
                float(self.args.get("ema_task_c", 1.0)), ema_alpha, 1.0 - ema_alpha ** E))
        sk = self._softk
        if sk is not None:
            sk["acc_start"] = self._probe_acc(sk["ld_ho_eval"])
        self._trace_acc = {"old": 0.0, "new": 0.0, "steal": 0.0, "win": 0.0, "n": 0}
        prog_bar = tqdm(range(self.args["epochs"]))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            # Soft-k phase 1: train on D_tr, held-out gates step on D_ho; phase 2: full data, gates frozen.
            in_p1 = sk is not None and epoch < sk["epochs"]
            loader = sk["ld_tr"] if in_p1 else train_loader
            for i, (_, inputs, targets) in enumerate(loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                outputs = self._network(inputs,self._cur_task,Train=True)
                logits = outputs["logits"]
                fake_targets = targets - self._known_classes
                classlogits = self._network.simple_fc(outputs["feature"],fake_targets)["logits"]
                loss_etf = F.cross_entropy(
                    logits, fake_targets
                )
                loss_ac = F.cross_entropy(
                    classlogits , fake_targets
                )
                loss = loss_etf + loss_ac
                if self.trace_lambda > 0 and self._cur_task > 0:
                    loss = loss + self.trace_lambda * self._trace_loss(inputs, targets, logits, fake_targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if in_p1 and (i + 1) % sk["every"] == 0:
                    self._gate_step(sk)
                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(fake_targets.expand_as(preds)).cpu().sum()
                total += len(targets)
            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            self._network.backbone.EMA(ema_alpha)
            if sk is not None and epoch == sk["epochs"] - 1:
                self._softk_finish(sk)
            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self._cur_task,
                epoch + 1,
                self.args["epochs"],
                losses / len(loader),
                train_acc,
            )
            prog_bar.set_description(info)
            logging.info(info)

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs,self._cur_task)["logits"]
            # Fewer logits than topk (e.g. first task with 2 or 4 classes): take what
            # exists and pad with -1 so the [bs, topk] shape used downstream is kept.
            k_eval = min(self.topk, outputs.shape[1])
            predicts = torch.topk(
                outputs, k=k_eval, dim=1, largest=True, sorted=True
            )[
                1
            ]  # [bs, k_eval]
            if k_eval < self.topk:
                pad = torch.full(
                    (predicts.shape[0], self.topk - k_eval), -1,
                    dtype=predicts.dtype, device=predicts.device,
                )
                predicts = torch.cat([predicts, pad], dim=1)  # [bs, topk]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        return np.concatenate(y_pred), np.concatenate(y_true)
    def _compute_accuracy_EMA_Task(self, model, loader, Top=5):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            targets_cpu = targets.cpu()
            batch_size = inputs.size(0)
            with torch.no_grad():
                res = model.forward_EMA(inputs)
                outputs = res["logits"]
                SL_x = res["SL_x"]
                SL_floor = res.get("SL_floor", None)
                topk = min(self.args.get("k", Top), outputs.shape[1])
                if self.args.get("k_strategy", "fixed") == "dynamic":
                    probs = torch.softmax(outputs / max(self.args.get("k_temperature", 1.0), 1e-6), dim=1)
                    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1)
                    norm_entropy = entropy / max(np.log(max(outputs.shape[1], 2)), 1e-6)
                    topk = int((self.args.get("k_min", 1) + torch.ceil(norm_entropy * (self.args.get("k_max", Top) - self.args.get("k_min", 1))).long()).clamp(self.args.get("k_min", 1), min(self.args.get("k_max", Top), outputs.shape[1])).max().item())
                top5_values, top5_indices = torch.topk(outputs, k=min(topk, outputs.shape[1]), largest=True, sorted=True)
                Task_ids_batch = top5_indices // self.args["init_cls"]
                Task_ids_batch = Task_ids_batch.cpu().tolist()
                unique_sorted_Task_ids = [self.deduplicate_and_sort(task_ids) for task_ids in Task_ids_batch]
                all_logits = []
                for idx in range(batch_size):
                    x_floor = SL_floor[idx:idx + 1] if SL_floor is not None else None
                    logit = self._network.forwardnew(
                        SL_x[idx:idx + 1], unique_sorted_Task_ids[idx], x_floor=x_floor
                    )["logits"]
                    all_logits.append(logit)
                outputs = torch.cat(all_logits, dim=0)
            predicts = torch.max(outputs, dim=1)[1]
            predicts_cpu = predicts.cpu()
            correct += (predicts_cpu == targets_cpu).sum()
            total += len(targets)
        top1_accuracy = np.around(correct.item() * 100 / total, decimals=2)
        return {
            "top1_accuracy": top1_accuracy,
        }
    def deduplicate_and_sort(self,arr):
        unique_elements = set(arr)
        sorted_result = sorted(unique_elements)
        return sorted_result