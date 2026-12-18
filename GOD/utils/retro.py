"""RetroGOD — tiện ích (C1 trong .md/RetroGOD_plan.md).

Tính chất nền: sau task j, đường đặc trưng của đầu j (thân + LoRA_j + norm) đóng băng
=> z_j(x) (768-d) không đổi. Thống kê lớp của task j trong không gian z_j lưu một lần là đúng mãi;
ảnh task sau đi qua đường j là mẫu OOD thật cho đầu j.

Mọi hàm độc lập mô hình (torch), trừ `extract_path_feats` cần backbone.
"""
import copy
import hashlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------- đặc trưng
@torch.no_grad()
def extract_path_feats(backbone, loader, device, heads, max_n=None, return_ids=False):
    """Trả đặc trưng và nhãn trên CPU, kèm ID mẫu nếu `return_ids` bật."""
    was = backbone.training
    backbone.eval()
    out = {j: [] for j in heads}
    ys, sample_ids, n = [], [], 0
    for ids, x, y in loader:
        x = x.to(device)
        for j in heads:
            f, _ = backbone(x, [j])
            out[j].append(f.float().cpu())
        ys.append(y.cpu())
        if return_ids:
            sample_ids.append(ids.cpu())
        n += len(y)
        if max_n is not None and n >= max_n:
            break
    backbone.train(was)
    feats = {j: torch.cat(v, 0) for j, v in out.items()}
    labels = torch.cat(ys, 0)
    if return_ids:
        return feats, labels, torch.cat(sample_ids, 0)
    return feats, labels


# ----------------------------------------------------------------- đầu j
def head_logits(fc, mapping, z):
    """Cùng phép tính với Multi_lora_etf.forward nhưng với `mapping` tuỳ ý (bản học lại)."""
    x = fc.hidden_layer(z)
    x = mapping(x)
    x = x / torch.norm(x, p=2, dim=1, keepdim=True)
    etf = F.normalize(fc.etf_vec.T, p=2, dim=1)
    return F.linear(x, etf) / 0.1


# ----------------------------------------------------------------- C0 thống kê
class HeadStats:
    """mean theo lớp (nhãn trong task 0..C-1) + hiệp phương sai chung đã co rút."""

    def __init__(self, feats, labels, n_cls, shrink=0.1):
        d = feats.shape[1]
        f = feats.double()
        gm = f.mean(0)
        mu = torch.stack([f[labels == c].mean(0) if (labels == c).any() else gm
                          for c in range(n_cls)])
        res = f - mu[labels]
        cov = res.t() @ res / max(len(f) - 1, 1)
        cov = (1 - shrink) * cov + shrink * (cov.trace() / d) * torch.eye(d, dtype=cov.dtype)
        cov = cov + 1e-6 * torch.eye(d, dtype=cov.dtype)
        self.n_cls = n_cls
        self.dim = d
        self.n = int(len(f))
        self.mu = mu.float()
        self.chol = torch.linalg.cholesky(cov).float()

    def sample(self, n_per_class, gen, tau=1.0):
        """z ~ N(mu_c, tau^2 Sigma). Trả (z [C*n,d], y)."""
        eps = torch.randn(self.n_cls, n_per_class, self.dim, generator=gen)
        z = self.mu[:, None, :] + tau * (eps @ self.chol.t())
        y = torch.arange(self.n_cls).repeat_interleave(n_per_class)
        return z.reshape(-1, self.dim), y

    def sample_batch(self, bs, gen, tau=1.0):
        y = torch.randint(0, self.n_cls, (bs,), generator=gen)
        eps = torch.randn(bs, self.dim, generator=gen)
        return self.mu[y] + tau * (eps @ self.chol.t()), y

    def nbytes(self):
        return 4 * (self.mu.numel() + self.chol.numel())


# ----------------------------------------------------------------- C2 học lại
def _auc(pos, neg):
    """AUROC (pos điểm cao hơn neg) bằng xếp hạng; không phụ thuộc sklearn."""
    s = np.concatenate([pos, neg])
    # xếp hạng trung bình khi hoà
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = (csum - (cnt - 1) / 2.0)
    ranks = avg[inv]
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


@dataclass(frozen=True)
class RefitSchedule:
    """Replay the real arm's CPU generator from immediately after its holdout split."""

    permutation: torch.Tensor
    n_holdout: int
    generator_state: torch.Tensor

    @classmethod
    def from_pool(cls, size, val_frac, gen):
        return cls(torch.randperm(size, generator=gen), int(size * val_frac), gen.get_state())

    @property
    def n_train(self):
        return len(self.permutation) - self.n_holdout

    def split(self, features):
        if len(features) != len(self.permutation):
            raise ValueError("Refit pool size differs from the schedule")
        return features[self.permutation[self.n_holdout:]], features[self.permutation[:self.n_holdout]]


def update_digest(digest, tensor):
    array = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    digest.update(array)


def consolidate_head(fc, j, stats, ood, cfg, device, gen, ood_is_real=True, *,
                     schedule=None, diagnostic_ood=None):
    """Học lại mapping_layer[j] (chỉ lớp này). Trả (mapping mới, log dict).

    ood: [N,768] float tensor (CPU) hoặc None (chỉ giữ ID). Hold-out nội bộ `val_frac` của OOD.
    cfg: lambda_ood, lambda_reg, epochs, lr, ood_loss ('uniform'|'margin'), margin_m, val_frac, bs.
    """
    m0 = fc.mapping_layer[j]
    m = copy.deepcopy(m0).to(device)
    p0 = [p.detach().clone() for p in m.parameters()]
    for p in m.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    bs = cfg.get("bs", 256)

    ood_tr = ood_va = None
    if schedule is not None:
        gen.set_state(schedule.generator_state)
        ood_tr, ood_va = ood, diagnostic_ood
        if ood_va is not None and len(ood_va) == 0:
            ood_va = None
        if ood_tr is not None and len(ood_tr) != schedule.n_train:
            raise ValueError("Refit training pool size differs from the schedule")
    elif ood is not None and len(ood) > 0:
        perm = torch.randperm(len(ood), generator=gen)
        nv = int(len(ood) * cfg.get("val_frac", 0.1))
        ood_va = ood[perm[:nv]] if nv > 0 else None
        ood_tr = ood[perm[nv:]]
    if ood_tr is not None:
        h_ood = fc.hidden_layer(ood_tr.to(device)).detach()
    n_draw = schedule.n_train if schedule is not None else (0 if ood_tr is None else len(ood_tr))
    steps_id = int(np.ceil(stats.n_cls * cfg["pseudo_per_class"] / bs))
    steps = max(steps_id, int(np.ceil(n_draw / bs)) if n_draw else 1)

    n_cls = stats.n_cls

    def score(mapping, z):
        with torch.no_grad():
            return head_logits(fc, mapping, z.to(device))[:, :n_cls].max(1)[0].cpu().numpy()

    info = {}
    # đo trước (pseudo-ID mới vs OOD giữ riêng)
    zid_v, yid_v = stats.sample(max(10, cfg["pseudo_per_class"] // 4), gen)
    if schedule is not None:
        draws = hashlib.sha256()
        indices = hashlib.sha256()
        for tensor in (schedule.permutation, zid_v, yid_v):
            update_digest(draws, tensor)
    def val_metrics(mapping):
        with torch.no_grad():
            lg = head_logits(fc, mapping, zid_v.to(device))[:, :n_cls]
            acc = (lg.argmax(1).cpu() == yid_v).float().mean().item()
        auc = _auc(score(mapping, zid_v), score(mapping, ood_va)) if ood_va is not None else float("nan")
        return acc, auc
    info["acc_before"], info["auc_before"] = val_metrics(m0)
    margin_m = cfg.get("margin_m")
    if margin_m is None:  # tự động: phân vị 10% điểm max-logit của pseudo-ID ở đầu gốc
        margin_m = float(np.percentile(score(m0, zid_v), 10))
    info["margin_m"] = margin_m

    updates = 0
    with torch.enable_grad():
        for ep in range(cfg["epochs"]):
            for _ in range(steps):
                zid, yid = stats.sample_batch(bs, gen)
                lg = head_logits(fc, m, zid.to(device))[:, :n_cls]
                loss = F.cross_entropy(lg, yid.to(device))
                if n_draw:
                    idx = torch.randint(0, n_draw, (bs,), generator=gen)
                    if schedule is not None:
                        update_digest(indices, idx)
                if schedule is not None:
                    update_digest(draws, zid)
                    update_digest(draws, yid)
                if ood_tr is not None:
                    x = m(h_ood[idx.to(device)])
                    x = x / torch.norm(x, p=2, dim=1, keepdim=True)
                    lo = F.linear(x, F.normalize(fc.etf_vec.T[:n_cls], p=2, dim=1)) / 0.1
                    if cfg["ood_loss"] == "margin":
                        l_ood = F.relu(lo.max(1)[0] - margin_m).mean()
                    else:  # uniform: KL tới phân bố đều (đến hằng số)
                        l_ood = -F.log_softmax(lo, 1).mean(1).mean()
                    loss = loss + cfg["lambda_ood"] * l_ood
                reg = sum(((p - q) ** 2).sum() for p, q in zip(m.parameters(), p0))
                loss = loss + cfg["lambda_reg"] * reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                updates += 1
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    info["acc_after"], info["auc_after"] = val_metrics(m)
    info["n_ood"] = 0 if ood_tr is None else int(len(ood_tr))
    if schedule is not None:
        info.update(updates=updates, pseudo_sha256=draws.hexdigest(), index_sha256=indices.hexdigest(),
                    validation_id_count=len(zid_v), pseudo_train_draws=updates * bs)
    return m, info


# ----------------------------------------------------------------- Round 2: phát lại mẫu M1
def replay_refit_draws(stats, schedule, cfg, score_fn, gen=None):
    """Replay the exact CPU draws the real M1 refit consumed in `consolidate_head`.

    Order after `schedule.generator_state`: one `stats.sample` (validation pseudo-IDs), then per step
    one `sample_batch` and one `randint`. Each pseudo-ID batch is passed to `score_fn` (batch -> 1-D scores)
    and dropped, so only scalar scores are retained. Returns those scores, negative indices and the same
    `updates`, `pseudo_sha256`, `index_sha256` that `consolidate_head` reports. Touches no model state
    and uses its own generator unless `gen` is given.
    """
    gen = torch.Generator() if gen is None else gen
    gen.set_state(schedule.generator_state)
    bs = cfg.get("bs", 256)
    n_draw = schedule.n_train
    if n_draw <= 0:
        raise ValueError("Replay requires a non-empty real training pool")
    steps = max(int(np.ceil(stats.n_cls * cfg["pseudo_per_class"] / bs)), int(np.ceil(n_draw / bs)))
    val_z, val_y = stats.sample(max(10, cfg["pseudo_per_class"] // 4), gen)
    draws, indices = hashlib.sha256(), hashlib.sha256()
    for tensor in (schedule.permutation, val_z, val_y):
        update_digest(draws, tensor)
    scores, picks = [], []
    for _ in range(cfg["epochs"] * steps):
        zid, yid = stats.sample_batch(bs, gen)
        idx = torch.randint(0, n_draw, (bs,), generator=gen)
        update_digest(indices, idx)
        update_digest(draws, zid)
        update_digest(draws, yid)
        scores.append(np.asarray(score_fn(zid), dtype=np.float64).reshape(-1))
        picks.append(idx)
    return dict(validation_z=val_z, validation_y=val_y, pseudo_scores=np.concatenate(scores),
                indices=torch.cat(picks, 0), updates=len(picks),
                pseudo_sha256=draws.hexdigest(), index_sha256=indices.hexdigest())


def tensor_sha256(tensor):
    digest = hashlib.sha256()
    update_digest(digest, tensor)
    return digest.hexdigest()


# ----------------------------------------------------------------- Round 2: affine dương theo đầu
PLATT_LAMBDA = 1e-4     # λ_aff, khoá trước khi xem kết quả (score-only plan mục 4.3)
PLATT_ALPHA_MIN = 1e-3
PLATT_TOL = 1e-10
PLATT_MAX_ITER = 100


def _softplus(v):
    return np.logaddexp(0.0, v)


def _sigmoid(v):
    return 0.5 * (1.0 + np.tanh(0.5 * v))


def platt_objective(alpha, beta, z_pos, z_neg, lam=PLATT_LAMBDA):
    """½ E_P ζ(-(αz+β)) + ½ E_N ζ(αz+β) + λ[(α-1)² + β²], float64."""
    return (0.5 * _softplus(-(alpha * z_pos + beta)).mean() + 0.5 * _softplus(alpha * z_neg + beta).mean()
            + lam * ((alpha - 1.0) ** 2 + beta ** 2))


def _platt_grad_hess(alpha, beta, z_pos, z_neg, lam):
    up, un = alpha * z_pos + beta, alpha * z_neg + beta
    gp, gn = -_sigmoid(-up), _sigmoid(un)          # dζ/du cho từng phía
    wp, wn = _sigmoid(up) * _sigmoid(-up), _sigmoid(un) * _sigmoid(-un)
    g = np.array([0.5 * (gp * z_pos).mean() + 0.5 * (gn * z_neg).mean() + 2 * lam * (alpha - 1.0),
                  0.5 * gp.mean() + 0.5 * gn.mean() + 2 * lam * beta])
    h = np.array([[0.5 * (wp * z_pos ** 2).mean() + 0.5 * (wn * z_neg ** 2).mean() + 2 * lam,
                   0.5 * (wp * z_pos).mean() + 0.5 * (wn * z_neg).mean()],
                  [0.5 * (wp * z_pos).mean() + 0.5 * (wn * z_neg).mean(),
                   0.5 * wp.mean() + 0.5 * wn.mean() + 2 * lam]])
    return g, h


def _newton_free(z_pos, z_neg, lam, tol, max_iter):
    """Newton có lùi bước từ (1, 0) cho bài toán không ràng buộc."""
    x = np.array([1.0, 0.0])
    f = platt_objective(x[0], x[1], z_pos, z_neg, lam)
    for it in range(max_iter + 1):
        g, h = _platt_grad_hess(x[0], x[1], z_pos, z_neg, lam)
        residual = float(np.abs(g).max())
        if residual < tol:
            return x, it, residual
        if it == max_iter:
            break
        step = -np.linalg.solve(h, g)
        slope = float(g @ step)
        t, accepted = 1.0, False
        for _ in range(60):
            cand = x + t * step
            fc_ = platt_objective(cand[0], cand[1], z_pos, z_neg, lam)
            if np.isfinite(fc_) and fc_ <= f + 1e-4 * t * slope + 1e-15 * (1.0 + abs(f)):
                x, f, accepted = cand, fc_, True
                break
            t *= 0.5
        if not accepted:
            raise RuntimeError("Platt Newton line search failed")
    raise RuntimeError(f"Platt Newton did not converge in {max_iter} iterations (residual {residual:.3e})")


def _newton_beta(alpha, z_pos, z_neg, lam, tol, max_iter):
    """Tối ưu β với α cố định (lồi chặt một chiều)."""
    beta = 0.0
    f = platt_objective(alpha, beta, z_pos, z_neg, lam)
    for it in range(max_iter + 1):
        g, h = _platt_grad_hess(alpha, beta, z_pos, z_neg, lam)
        if abs(g[1]) < tol:
            return beta, it, g
        if it == max_iter:
            break
        step = -g[1] / h[1, 1]
        t, accepted = 1.0, False
        for _ in range(60):
            cand = beta + t * step
            fc_ = platt_objective(alpha, cand, z_pos, z_neg, lam)
            if np.isfinite(fc_) and fc_ <= f + 1e-4 * t * g[1] * step + 1e-15 * (1.0 + abs(f)):
                beta, f, accepted = cand, fc_, True
                break
            t *= 0.5
        if not accepted:
            raise RuntimeError("Platt boundary line search failed")
    raise RuntimeError(f"Platt boundary solve did not converge in {max_iter} iterations")


def fit_platt_affine(z_pos, z_neg, lam=PLATT_LAMBDA, alpha_min=PLATT_ALPHA_MIN, tol=PLATT_TOL,
                     max_iter=PLATT_MAX_ITER):
    """Balanced logistic affine u = αz + β with α >= alpha_min, prior toward (1, 0).

    Raises on non-finite input, line-search failure or non-convergence; never falls back silently.
    The iteration budget `max_iter` is shared by the boundary check and the interior Newton solve.
    Returns dict(alpha, beta, iterations, grad_norm (projected KKT residual, < tol), boundary).
    """
    zp = np.asarray(z_pos, dtype=np.float64).reshape(-1)
    zn = np.asarray(z_neg, dtype=np.float64).reshape(-1)
    if len(zp) == 0 or len(zn) == 0:
        raise ValueError("Platt fit requires positive and negative samples")
    if not (np.isfinite(zp).all() and np.isfinite(zn).all()):
        raise ValueError("Platt fit received non-finite scores")
    if not lam > 0:
        raise ValueError("lam must be positive")
    # Biên dưới được quyết định riêng: tối ưu β tại α_min, nếu ∂L/∂α >= 0 thì đó là nghiệm.
    beta, iters, g = _newton_beta(float(alpha_min), zp, zn, lam, tol, max_iter)
    if g[0] >= 0:
        alpha, boundary = float(alpha_min), 1
        residual = abs(float(g[1]))            # phần dư KKT đã chiếu: max(|g_β|, max(-g_α, 0)) với g_α >= 0
    else:
        (alpha, beta), extra, residual = _newton_free(zp, zn, lam, tol, max_iter - iters)
        iters += extra
        boundary = 0
        if not alpha > alpha_min:
            raise RuntimeError(f"Platt interior solution violates the bound (alpha={alpha:.3e})")
    if not residual < tol:
        raise RuntimeError(f"Platt residual {residual:.3e} is not below {tol:.1e}")
    return dict(alpha=float(alpha), beta=float(beta), iterations=int(iters), grad_norm=float(residual),
                boundary=boundary)


def evaluator_scores(raw, a, b):
    """The evaluator's arithmetic: float32 raw max-logits, then `a * x + b` in float32 (as in `score_heads`)."""
    x = torch.as_tensor(np.asarray(raw, dtype=np.float32))
    return (a * x + b).numpy()


def count_ties(values):
    """Number of values merged by equality (n - number of distinct values)."""
    v = np.asarray(values).reshape(-1)
    return int(len(v) - len(np.unique(v)))


def balanced_logloss(u_pos, u_neg):
    """½ mean ζ(-u) trên pseudo-ID + ½ mean ζ(u) trên negative, float64."""
    up = np.asarray(u_pos, dtype=np.float64)
    un = np.asarray(u_neg, dtype=np.float64)
    return float(0.5 * _softplus(-up).mean() + 0.5 * _softplus(un).mean())


# ----------------------------------------------------------------- C3 hiệu chỉnh
def fit_zscore(scores):
    s = np.asarray(scores, dtype=np.float64)
    return float(s.mean()), float(s.std() + 1e-6)


def fit_logistic(s_id, s_ood, iters=200):
    """log-odds a*s+b: ID=1, OOD=0 (hồi quy logistic 2 tham số, L-BFGS)."""
    s = torch.tensor(np.concatenate([s_id, s_ood]), dtype=torch.float64)
    y = torch.tensor(np.concatenate([np.ones(len(s_id)), np.zeros(len(s_ood))]), dtype=torch.float64)
    mu, sd = s.mean(), s.std() + 1e-6
    sn = (s - mu) / sd
    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=iters)
    def closure():
        opt.zero_grad()
        l = F.binary_cross_entropy_with_logits(w[0] * sn + w[1], y) + 1e-4 * (w ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    a = (w[0] / sd).item()
    b = (w[1] - w[0] * mu / sd).item()
    return a, b


def calibrate_head(scores_id, scores_ood=None, mode="z"):
    """Trả (a, b): điểm hiệu chỉnh = a*s + b.
    z: chuẩn hoá theo pseudo-ID (mọi đầu). logistic: đầu có OOD thật dùng log-odds, đầu mới dùng z."""
    m, d = fit_zscore(scores_id)
    if mode == "logistic" and scores_ood is not None and len(scores_ood) > 0:
        return fit_logistic(np.asarray(scores_id), np.asarray(scores_ood))
    return 1.0 / d, -m / d


# ----------------------------------------------------------------- outlier tổng hợp (NPOS rút gọn)
def synth_outliers(stats, n, gen, tau=2.0):
    """Mẫu từ Gaussian phồng tau lần (ngoài lớp vỏ điển hình của ID). Bản rút gọn của NPOS."""
    z, _ = stats.sample_batch(n, gen, tau=tau)
    return z
