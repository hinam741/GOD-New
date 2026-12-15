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
from torch.utils.data import Subset
from utils.null_space import (rng_guard, collect_cov, null_energy, design_A,
                              NullSpaceState)
from utils.retro_learner import RetroMixin
num_workers = 8


class Learner(RetroMixin, BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self._network = IncrementalNet_ETF_mutli_lora(args, True)
        self.lora_ids = []
        self._means = None
        self._old_network =None
        self.all_ema3 = []
        # --- NullSplit (mọi khoá mặc định tắt -> hành vi = GOD gốc) ---
        self._ns_probe = bool(args.get("ns_probe", False))
        self._ns_on = bool(args.get("nullsplit", False)) or self._ns_probe
        self._ns_blocks = list(range(args.get("free", 9)))  # thân chung: block < điểm chia
        self._ns_state = NullSpaceState(self._ns_blocks) if self._ns_on else None
        self._retro_init()  # RetroGOD (khoá `retro` mặc định tắt)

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
            if self._ns_on:
                self._ns_state.add_task(self._ns_measure())
                logging.info("[NS] task=0 C_old khởi tạo từ dữ liệu task 0 (thân sau task 0)")
            result3 = self._compute_accuracy_EMA_Task(self._network, test_loader,Top=3)
            self.all_ema3.append(result3['top1_accuracy'])
            self._log_wp_tp()
            self._retro_after_task()
        else:
            ns_plan = self._ns_prepare() if self._ns_on else None
            drift_ref = self._drift_ref() if self.args.get("ns_drift_log", False) else None
            self._network.backbone.add_task()
            self.lora_ids.append(self._cur_task)
            for param in self._network.parameters():
                param.requires_grad = False
            self._network.backbone.unfreeze_lora([self._cur_task],self.args["free"])
            if ns_plan is not None and ns_plan["As"]:
                self._network.backbone.ns_begin(ns_plan["As"], ns_plan["scale"])
                self._network.to(self._device)
            self._network.update_simplefc(self._total_classes)
            for param in self._network.simple_fc.parameters():
                param.requires_grad = True
            self._network.to(self._device)
            self._network.fc.add_task_layer()
            self._network.to(self._device)
            ns_lr = self.args.get("ns_lr", None)
            if ns_plan is not None and ns_plan["As"] and ns_lr is not None and ns_lr != self.args["lrate"]:
                ns_ids = {id(p) for p in self._ns_params()}
                groups = [
                    {"params": [p for p in self._network.parameters() if id(p) not in ns_ids]},
                    {"params": self._ns_params(), "lr": ns_lr},
                ]
                optimizer = optim.SGD(groups, lr=self.args["lrate"], momentum=0.9,
                                      weight_decay=self.args["weight_decay"])
            else:
                optimizer = optim.SGD(
                    self._network.parameters(),
                    lr=self.args["lrate"],
                    momentum=0.9,
                    weight_decay=self.args["weight_decay"],
                )  # 1e-5
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args['init_epoch'],
                                                             eta_min=self.args['min_lr'])
            if ns_plan is not None and ns_plan["As"]:
                logging.info("[NS] task={} tham số null học thêm: {}".format(
                    self._cur_task, sum(p.numel() for p in self._ns_params())))
            self._update_representation(train_loader, test_loader, optimizer, scheduler)
            if ns_plan is not None:
                self._ns_finish(ns_plan)  # gộp TRƯỚC khi đánh giá
            if drift_ref is not None:
                self._drift_report(drift_ref)
            result3 = self._compute_accuracy_EMA_Task(self._network, test_loader,Top=3)
            self.all_ema3.append(result3['top1_accuracy'])
            self._log_wp_tp()
            self._retro_after_task()


    # ------------------------------------------------------------------ NullSplit
    def _ns_params(self):
        return [p for n, p in self._network.backbone.named_parameters() if n.endswith("ns_B")]

    def _ns_loader(self, classes, source, n_max, tag=0):
        """Loader KHÔNG xáo, tập con cố định (RandomState cục bộ, không đụng RNG toàn cục)."""
        ds = self.data_manager.get_dataset(classes, source=source, mode="test")
        n = min(len(ds), n_max)
        rs = np.random.RandomState(int(self.args["seed"]) * 1000 + self._cur_task * 10 + tag)
        idx = np.sort(rs.choice(len(ds), n, replace=False))
        return DataLoader(Subset(ds, idx), batch_size=self.args["batch_size"],
                          shuffle=False, num_workers=num_workers)

    def _ns_measure(self):
        """Hiệp phương sai đầu vào Q/K/V của task hiện tại, ở thân hiện tại (không đổi RNG huấn luyện)."""
        n_max = self.args.get("ns_batches", 20) * self.args["batch_size"]
        with rng_guard():
            loader = self._ns_loader(np.arange(self._known_classes, self._total_classes), "train", n_max)
            return collect_cov(self._network.backbone, loader, self._device, self._ns_blocks)

    def _ns_prepare(self):
        """Task t >= 1, TRƯỚC khi học: đo C_new, tính rho, chọn block, thiết kế A."""
        t = self._cur_task
        eps = self.args.get("ns_eps", 0.97)
        r = self.args.get("ns_rank", 16)
        mode = self.args.get("ns_mode", "all")
        cov = self._ns_measure()
        U, rho, kdim = {}, {}, {}
        for l in self._ns_blocks:
            U[l] = self._ns_state.U(l, eps)
            rho[l] = null_energy(cov[l][0], U[l])
            kdim[l] = 0 if U[l] is None else int(U[l].shape[1])
        if self._ns_probe:
            opened = []
        elif mode in ("all", "free"):
            opened = list(self._ns_blocks)
        elif mode in ("sel", "rand"):
            rho_min = self.args.get("ns_rho_min", None)
            if rho_min is None:
                raise ValueError("ns_mode=sel/rand cần ns_rho_min (đặt theo phân bố rho đo ở N1, trên dữ liệu train).")
            ok = [l for l in self._ns_blocks if rho[l] >= rho_min]
            if self.args.get("ns_sel_form", "mask") == "window":
                opened = []
                for l in reversed(self._ns_blocks):
                    if rho[l] >= rho_min:
                        opened.insert(0, l)
                    else:
                        break
            else:
                opened = ok
            if mode == "rand":
                rs = np.random.RandomState(int(self.args["seed"]) * 1000 + t * 10 + 7)
                opened = sorted(rs.choice(self._ns_blocks, len(opened), replace=False).tolist())
        else:
            raise ValueError("ns_mode không hợp lệ: {}".format(mode))
        As, ranks = {}, {}
        for l in opened:
            rs = np.random.RandomState(int(self.args["seed"]) * 1000 + t * 100 + l)
            A, n, _ = design_A(cov[l][0], U[l], r, mode=("free" if mode == "free" else "null"), rng=rs)
            if n == 0:
                continue  # không còn hướng null -> không mở block này
            As[l], ranks[l] = A, n
        scale = self.args.get("ns_scale", None)
        if scale is None:
            scale = self._network.backbone.blocks[0].attn.q_proj.task_scaling_EMA
        for l in self._ns_blocks:
            logging.info("[NS] task={} block={} rho={:.4f} kdim={} open={} rank={}".format(
                t, l, rho[l], kdim[l], int(l in As), ranks.get(l, 0)))
        logging.info("[NS] task={} mode={} eps={} r={} probe={} opened={}".format(
            t, mode, eps, r, int(self._ns_probe), sorted(As.keys())))
        return {"cov": cov, "As": As, "scale": float(scale), "rho": rho}

    def _ns_finish(self, plan):
        """Sau khi học task t: gộp adapter vào thân, cập nhật C_old với thân đã gộp."""
        norms = self._network.backbone.ns_merge()
        if norms:
            logging.info("[NS] task={} đã gộp, ||dW||_F theo block: {}".format(
                self._cur_task, {l: round(v, 4) for l, v in norms.items()}))
            cov = self._ns_measure()
        else:
            cov = plan["cov"]  # thân không đổi -> C_new đã đo trước đó vẫn đúng
        self._ns_state.add_task(cov)

    def _drift_ref(self):
        """Đầu ra block (select-1) và feature Coarse của ảnh test task cũ, TRƯỚC khi học task t."""
        n = self.args.get("ns_drift_n", 128)
        with rng_guard():
            loader = self._ns_loader(np.arange(0, self._known_classes), "test", n, tag=5)
            return self._drift_feats(loader)

    def _drift_feats(self, loader):
        bb = self._network.backbone
        bb.eval()
        sl, ft = [], []
        with torch.no_grad():
            for _, inputs, _ in loader:
                f, sx = bb(inputs.to(self._device), [], True)
                sl.append(sx.float().cpu())
                ft.append(f.float().cpu())
        return torch.cat(sl), torch.cat(ft), loader

    def _drift_report(self, ref):
        sl0, ft0, loader = ref
        with rng_guard():
            sl1, ft1, _ = self._drift_feats(loader)
        d_sl = ((sl1 - sl0).flatten(1).norm(dim=1) / sl0.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item()
        d_ft = (1 - F.cosine_similarity(ft1, ft0, dim=1)).mean().item()
        logging.info("[NSDRIFT] task={} rel_L2(block{} out)={:.5f} 1-cos(feat)={:.5f} n={}".format(
            self._cur_task, self._network.backbone.select - 1, d_sl, d_ft, sl0.shape[0]))

    def _log_wp_tp(self):
        """TP (đúng task) / WP (đúng lớp khi biết task) — chế độ All, chỉ để đo."""
        if not self.args.get("log_wp_tp", False):
            return
        bounds, k = [], 0
        for t in range(self._cur_task + 1):
            sz = self.data_manager.get_task_size(t)
            bounds.append((k, k + sz))
            k += sz
        task_of = np.concatenate([np.full(b - a, t) for t, (a, b) in enumerate(bounds)])
        old = np.zeros(4)  # tp, wp, all, n  cho task cũ
        new = np.zeros(4)
        extra_old = extra_new = 0
        self._network.eval()
        with rng_guard():
            for _, inputs, targets in self.test_loader:
                with torch.no_grad():
                    logits = self._network(inputs.to(self._device), self._cur_task)["logits"].cpu()
                tg = targets.numpy()
                pred = logits.argmax(1).numpy()
                extra = pred >= k
                extra_old += int((extra & (tg < bounds[-1][0])).sum())
                extra_new += int((extra & (tg >= bounds[-1][0])).sum())
                for i in range(len(tg)):
                    t_gt = task_of[tg[i]]
                    a, b = bounds[t_gt]
                    t_pred = self._cur_task if extra[i] else task_of[pred[i]]
                    ok_tp = t_pred == t_gt
                    ok_wp = (int(logits[i, a:b].argmax()) + a) == tg[i]
                    ok_all = pred[i] == tg[i]
                    acc = new if t_gt == self._cur_task else old
                    acc += np.array([ok_tp, ok_wp, ok_all, 1])
        def fmt(v):
            return "TP={:.2f} WP={:.2f} ALL={:.2f} n={}".format(
                *(100 * v[:3] / max(v[3], 1)), int(v[3]))
        tot_v = old + new
        logging.info("[WPTP] task={} total: {} | old: {} | new: {}".format(
            self._cur_task, fmt(tot_v), fmt(old), fmt(new)))
        if extra_old or extra_new:
            logging.info("[RLEGACY] task=%d extra_global=%d old=%d new=%d",
                         self._cur_task, extra_old + extra_new, extra_old, extra_new)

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
            predicts = torch.topk(
                outputs, k=self.topk, dim=1, largest=True, sorted=True
            )[
                1
            ]  # [bs, topk]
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
                top5_values, top5_indices = torch.topk(outputs, k=Top, largest=True, sorted=True)
                Task_ids_batch = top5_indices // self.args["init_cls"]
                Task_ids_batch = Task_ids_batch.cpu().tolist()
                unique_sorted_Task_ids = [self.deduplicate_and_sort(task_ids) for task_ids in Task_ids_batch]
                all_logits = []
                for idx in range(batch_size):
                    logit = self._network.forwardnew(SL_x[idx:idx + 1], unique_sorted_Task_ids[idx])["logits"]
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
