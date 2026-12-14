"""NullSplit — tiện ích không gian null (C1 trong .md/NullSplit_plan.md).

Ý tưởng: ở mỗi block l của thân chung (0..8), đầu vào của Q/K/V là norm1(x) (d = 768).
  C_old^l  = Σ_{task cũ} E[x xᵀ]         (hiệp phương sai không chuẩn hoá, mọi token)
  U^l      = các vector riêng đầu của C_old^l giữ tỉ lệ năng lượng `eps`
  ρ_t^l    = tr((I - U Uᵀ) C_new^l) / tr(C_new^l)      (năng lượng task mới nằm ngoài U)
  A_t^l    = r vector riêng đầu của (I-UUᵀ) C_new (I-UUᵀ)   -> hàng của A vuông góc với U

Mọi hàm ở đây độc lập với mô hình (numpy / torch CPU), trừ `collect_cov` cần backbone.
"""
import contextlib
import random

import numpy as np
import torch


@contextlib.contextmanager
def rng_guard():
    """Lưu / trả trạng thái RNG (python, numpy, torch, cuda) để phép ĐO không làm lệch huấn luyện."""
    py = random.getstate()
    npst = np.random.get_state()
    tc = torch.get_rng_state()
    cu = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npst)
        torch.set_rng_state(tc)
        if cu is not None:
            torch.cuda.set_rng_state_all(cu)


def collect_cov(backbone, loader, device, blocks, max_batches=None, lora_ids=(0,)):
    """Hiệp phương sai trung bình E[x xᵀ] của đầu vào q_proj ở các block `blocks`.

    Trả về {l: (C[d,d] float64 CPU, n_token)}. Chạy eval, no_grad, đường LoRA `lora_ids`
    (thân chung: LoRA task 0, đóng băng) — cùng đường mà suy luận Coarse / Refined dùng.
    """
    acc = {l: None for l in blocks}
    cnt = {l: 0 for l in blocks}
    handles = []

    def make_hook(l):
        def hook(module, args):
            x = args[0].detach()
            x = x.reshape(-1, x.shape[-1]).float()
            g = (x.t() @ x).double()
            acc[l] = g if acc[l] is None else acc[l] + g
            cnt[l] += x.shape[0]
        return hook

    for l in blocks:
        handles.append(backbone.blocks[l].attn.q_proj.register_forward_pre_hook(make_hook(l)))
    was_training = backbone.training
    backbone.eval()
    try:
        with torch.no_grad():
            for i, (_, inputs, _) in enumerate(loader):
                if max_batches is not None and i >= max_batches:
                    break
                backbone(inputs.to(device), list(lora_ids))
    finally:
        for h in handles:
            h.remove()
        backbone.train(was_training)
    return {l: ((acc[l] / max(cnt[l], 1)).cpu(), cnt[l]) for l in blocks}


def old_subspace(C_old, eps):
    """U (d×k): vector riêng đầu của C_old giữ ≥ eps tổng năng lượng. C_old None / 0 -> None."""
    if C_old is None:
        return None
    C = 0.5 * (C_old + C_old.t())
    tot = torch.trace(C)
    if tot <= 0:
        return None
    w, V = torch.linalg.eigh(C)  # tăng dần
    w = w.flip(0).clamp_min(0)
    V = V.flip(1)
    cum = torch.cumsum(w, 0) / w.sum().clamp_min(1e-30)
    k = int(torch.searchsorted(cum, torch.tensor(float(eps), dtype=cum.dtype)).item()) + 1
    k = min(k, C.shape[0])
    return V[:, :k].contiguous()


def null_energy(C_new, U):
    """ρ = tr((I-UUᵀ) C_new)/tr(C_new). U None -> 1 (chưa có không gian con cũ)."""
    tot = torch.trace(C_new)
    if tot <= 0:
        return 0.0
    if U is None:
        return 1.0
    inside = torch.trace(U.t() @ C_new @ U)
    return float(((tot - inside) / tot).clamp(0, 1).item())


def design_A(C_new, U, r, mode="null", rng=None):
    """A (r×d, float32): hàng = hướng quan trọng nhất của task mới trong phần bù của U.

    mode "null": như trên. mode "free": r hàng Gaussian chuẩn hoá (không chiếu) — đối chứng H2.
    Trả (A, rank_eff, evals) với rank_eff = số hàng khác 0 (min(r, d-k, rank thực)).
    """
    d = C_new.shape[0]
    if mode == "free":
        rng = rng or np.random.RandomState(0)
        G = torch.from_numpy(rng.randn(r, d)).double()
        G = G / G.norm(dim=1, keepdim=True)
        return G.float(), r, None
    P = torch.eye(d, dtype=C_new.dtype)
    if U is not None:
        P = P - U @ U.t()
    M = P @ (0.5 * (C_new + C_new.t())) @ P
    w, V = torch.linalg.eigh(M)
    w = w.flip(0)
    V = V.flip(1)
    A = torch.zeros(r, d, dtype=C_new.dtype)
    n = 0
    thr = 1e-9 * max(float(torch.trace(C_new)), 1e-30)  # so với TỔNG năng lượng, không so với w[0] (có thể là nhiễu)
    for i in range(min(r, d)):
        if float(w[i]) <= thr:
            break
        A[i] = V[:, i]
        n += 1
    return A.float(), n, w[:r].clone()


class NullSpaceState:
    """Giữ C_old^l (tổng hiệp phương sai theo task) cho các block của thân chung."""

    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.C_old = {l: None for l in self.blocks}
        self.n_tasks = 0

    def add_task(self, cov):
        for l in self.blocks:
            C = cov[l][0]
            self.C_old[l] = C.clone() if self.C_old[l] is None else self.C_old[l] + C
        self.n_tasks += 1

    def U(self, l, eps):
        return old_subspace(self.C_old[l], eps)
