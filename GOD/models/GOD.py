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
            result3 = self._compute_accuracy_EMA_Task(self._network, test_loader,Top=3)
            self.all_ema3.append(result3['top1_accuracy'])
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
            # Per-task gates for this task are trainable when micro-gating is on.
            if self.args.get("use_gating", False) and len(self._network.backbone.per_task_gates) > 0:
                for param in self._network.backbone.per_task_gates[-1].parameters():
                    param.requires_grad = True
            self._network.to(self._device)
            optimizer = optim.SGD(
                self._network.parameters(),
                lr=self.args["lrate"],
                momentum=0.9,
                weight_decay=self.args["weight_decay"],
            )  # 1e-5
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args['init_epoch'],
                                                             eta_min=self.args['min_lr'])
            self._update_representation(train_loader, test_loader, optimizer, scheduler)
            if self.args.get("use_gating", False):
                self._log_gates(k_t)
            if self.args.get("lora_init_shared", False) or self.args.get("ema_shallow_frozen", False):
                self._log_f12(k_t)
            if self.args.get("ema_gate_mix", False) and self.args.get("use_gating", False):
                self._log_ema_gate()
            result3 = self._compute_accuracy_EMA_Task(self._network, test_loader,Top=3)
            self.all_ema3.append(result3['top1_accuracy'])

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

    def _update_representation(self, train_loader, test_loader, optimizer, scheduler):

        prog_bar = tqdm(range(self.args["epochs"]))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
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
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(fake_targets.expand_as(preds)).cpu().sum()
                total += len(targets)
            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            self._network.backbone.EMA(self.args["alpha"])
            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self._cur_task,
                epoch + 1,
                self.args["epochs"],
                losses / len(train_loader),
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