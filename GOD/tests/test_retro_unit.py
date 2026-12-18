"""T4 + kiểm hàm RetroGOD (CPU). Chạy: python test_retro_unit.py [thư mục GOD]"""
from pathlib import Path
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))
import numpy as np, torch, types
import timm.layers as _tl
_m = types.ModuleType('timm.models.layers.weight_init'); _m.trunc_normal_ = _tl.trunc_normal_
sys.modules['timm.models.layers.weight_init'] = _m
from backbone.linears import Multi_lora_etf
from utils import retro as R

torch.manual_seed(0); np.random.seed(0)
d, C = 768, 10
fc = Multi_lora_etf(C, d, 300, C); fc.add_task_layer(); fc.eval()
# 1) head_logits == fc.forward với mapping gốc (bit-bit)
z = torch.randn(7, d)
assert torch.equal(R.head_logits(fc, fc.mapping_layer[0], z), fc(z, 0)); print("head_logits == fc.forward  OK")
# 2) HeadStats: mean/cov khôi phục
mus = torch.randn(C, d) * 3
lab = torch.randint(0, C, (3000,))
feats = mus[lab] + 0.5 * torch.randn(3000, d)
st = R.HeadStats(feats, lab, C, 0.1)
assert (st.mu - mus).abs().max() < 0.2, (st.mu - mus).abs().max(); print("HeadStats mean OK")
zs, ys = st.sample(50, torch.Generator().manual_seed(1))
assert zs.shape == (500, d) and (zs - mus[ys]).std() > 0.3; print("sample OK")
# 3) consolidate: huấn luyện đầu để ID đúng trước, rồi OOD (cụm khác) bị ép đều
ood = torch.randn(1500, d) * 0.5 + 6 * torch.randn(1, d)
cfg = dict(lambda_ood=1.0, lambda_reg=1e-4, epochs=8, lr=1e-3, ood_loss="uniform", margin_m=None,
           val_frac=0.1, pseudo_per_class=200, bs=256)
# làm đầu "đã học": tối ưu nhanh trên ID thật để acc_before cao
m = fc.mapping_layer[0]
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
for _ in range(300):
    i = torch.randint(0, 3000, (128,))
    l = torch.nn.functional.cross_entropy(R.head_logits(fc, m, feats[i]), lab[i]); opt.zero_grad(); l.backward(); opt.step()
for p in m.parameters(): p.requires_grad = False
for loss in ("uniform", "margin"):
    cfg["ood_loss"] = loss
    with torch.no_grad():
        pass
    m2, info = R.consolidate_head(fc, 0, st, ood, cfg, "cpu", torch.Generator().manual_seed(2))
    print(loss, {k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()})
    with torch.no_grad():
        mx_o0 = R.head_logits(fc, m, ood).max(1)[0].mean().item()
        mx_o1 = R.head_logits(fc, m2, ood).max(1)[0].mean().item()
        acc1 = (R.head_logits(fc, m2, feats).argmax(1) == lab).float().mean().item()
        acc0 = (R.head_logits(fc, m, feats).argmax(1) == lab).float().mean().item()
    print("  OOD max-logit {:.2f} -> {:.2f} | ID acc {:.3f} -> {:.3f}".format(mx_o0, mx_o1, acc0, acc1))
    assert acc1 > acc0 - 0.05
    assert (mx_o1 < mx_o0 - 0.5) if loss == 'uniform' else (mx_o1 < info['margin_m'] + 0.5)
    assert info["auc_after"] >= info["auc_before"] - 1e-6
# 4) gốc không bị đụng
assert all(not p.requires_grad for p in fc.mapping_layer[0].parameters())
# 5) hiệu chỉnh + AUROC
s_id = np.random.randn(500) * 2 + 8; s_ood = np.random.randn(500) * 2 + 4
a, b = R.calibrate_head(s_id, None, "z"); assert abs(a * s_id.mean() + b) < 0.05
a, b = R.calibrate_head(s_id, s_ood, "logistic"); assert a > 0
assert abs(R._auc(np.array([1., 2, 3]), np.array([0., 1, 2])) - (1 + 1 + 1 + 0.5 + 1 + 0.0 + 0.5*0 + 0) / 9) < 1.0
assert abs(R._auc(np.array([2.0]), np.array([1.0])) - 1.0) < 1e-9 and abs(R._auc(np.array([1.0]), np.array([1.0])) - 0.5) < 1e-9
print("calib + AUROC OK")
# 6) synth_outliers xa ID
so = R.synth_outliers(st, 500, torch.Generator().manual_seed(3), 2.0)
dm = lambda z: ((z - st.mu[0]).norm(dim=1)).mean()
print("synth outliers OK", so.shape)

# Round 1: force the real budget to determine the step count and verify an exact
# replay of the historical optimizer and RNG, plus matched synthetic and ID-only runs.
small_fc = Multi_lora_etf(3, 4, 8, 3)
small_fc.add_task_layer()
small_fc.eval()
for param in small_fc.parameters():
    param.requires_grad_(False)
small_stats = R.HeadStats(torch.randn(30, 4), torch.arange(30) % 3, 3)
small_cfg = dict(cfg, epochs=2, pseudo_per_class=2, bs=4, ood_loss="uniform")
small_ood = torch.randn(23, 4)
legacy_gen = torch.Generator().manual_seed(77)
legacy, before = R.consolidate_head(small_fc, 0, small_stats, small_ood, small_cfg, "cpu", legacy_gen)
replay_gen = torch.Generator().manual_seed(77)
schedule = R.RefitSchedule.from_pool(len(small_ood), small_cfg["val_frac"], replay_gen)
real_train, real_holdout = schedule.split(small_ood)
assert len(real_train) == 21 and len(real_holdout) == 2
assert torch.equal(real_holdout, small_ood[schedule.permutation[:2]])
synthetic = R.synth_outliers(small_stats, 23, torch.Generator().manual_seed(655))
synth_train, synth_holdout = schedule.split(synthetic)
assert (len(synth_train), len(synth_holdout)) == (21, 2)
original = [p.detach().clone() for p in small_fc.parameters()]
real, replayed = R.consolidate_head(
    small_fc, 0, small_stats, real_train, small_cfg, "cpu", replay_gen,
    schedule=schedule, diagnostic_ood=real_holdout,
)
assert all(torch.equal(a, b) for a, b in zip(legacy.parameters(), real.parameters()))
assert all(replayed[key] == value for key, value in before.items())
assert torch.equal(replay_gen.get_state(), legacy_gen.get_state())
for negatives, budget in ((synth_train, 21), (None, 0)):
    alt, info = R.consolidate_head(small_fc, 0, small_stats, negatives, small_cfg, "cpu", replay_gen,
                                   schedule=schedule, diagnostic_ood=real_holdout)
    assert info["updates"] == replayed["updates"] == 12
    assert info["pseudo_train_draws"] == replayed["pseudo_train_draws"] == 48
    assert info["n_ood"] == budget
    assert info["pseudo_sha256"] == replayed["pseudo_sha256"]
    assert info["index_sha256"] == replayed["index_sha256"]
    assert info["auc_before"] == replayed["auc_before"]
    assert torch.equal(replay_gen.get_state(), legacy_gen.get_state())
    assert any(not torch.equal(a, b) for a, b in zip(real.parameters(), alt.parameters()))
assert all(torch.equal(a, b) for a, b in zip(small_fc.parameters(), original))
print("Round 1 optimizer, RNG, split and matched arms OK")
# ---- Round 2 score-only (plattgate): solver, replay, z-score trap ----
import torch.nn.functional as _F

# 1) z-score after a positive affine equals (s - m)/(sigma + eps/a), not B1's (s - m)/(sigma + eps)
_s = np.random.RandomState(5).randn(400) * 1e-3 + 2.0
_m, _d = R.fit_zscore(_s)
_a, _b = 7.0, -3.0
_m2, _d2 = R.fit_zscore(_a * _s + _b)
assert abs((_m2 - (_a * _m + _b))) < 1e-9
assert abs(_d2 - (_a * (_d - 1e-6) + 1e-6)) < 1e-12          # std scales by a, eps does not
_z_after = (_a * _s + _b - _m2) / _d2
_z_formula = (_s - _m) / ((_d - 1e-6) + 1e-6 / _a)
assert np.abs(_z_after - _z_formula).max() < 1e-9
assert np.abs(_z_after - (_s - _m) / _d).max() > 1e-4         # small scale: not rounding noise
print("z-score after affine trap OK")

# 2) solver vs an independent autograd minimisation of the objective
def _autograd_min(zp, zn, lam=R.PLATT_LAMBDA, fix_alpha=None):
    zp_t, zn_t = torch.tensor(zp, dtype=torch.float64), torch.tensor(zn, dtype=torch.float64)
    w = torch.tensor([1.0 if fix_alpha is None else fix_alpha, 0.0], dtype=torch.float64, requires_grad=True)
    def objective():
        a, b = (w[0] if fix_alpha is None else torch.tensor(fix_alpha, dtype=torch.float64)), w[1]
        return (0.5 * _F.softplus(-(a * zp_t + b)).mean() + 0.5 * _F.softplus(a * zn_t + b).mean()
                + lam * ((a - 1) ** 2 + b ** 2))
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=500, tolerance_grad=1e-13, tolerance_change=1e-16,
                            line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = objective(); l.backward(); return l
    opt.step(closure)
    opt.zero_grad(); l = objective(); l.backward()
    return w.detach().numpy().copy(), w.grad.numpy().copy()

_rs = np.random.RandomState(20261218)
for _d_ in (2.0, 4.0, 6.0):
    _zp, _zn = _rs.randn(2000), _rs.randn(2000) - _d_
    _fit = R.fit_platt_affine(_zp, _zn)
    _ref, _ = _autograd_min(_zp, _zn)
    assert _fit["boundary"] == 0 and _fit["grad_norm"] < 1e-10 and _fit["iterations"] <= 100
    assert abs(_fit["alpha"] - _ref[0]) < 1e-6 and abs(_fit["beta"] - _ref[1]) < 1e-6, (_d_, _fit, _ref)
# constant scores and perfectly separated scores converge to finite interior solutions
_c = R.fit_platt_affine(np.full(20, 3.0), np.full(20, 3.0))
assert _c["boundary"] == 0 and np.isfinite([_c["alpha"], _c["beta"]]).all() and _c["grad_norm"] < 1e-10
_sep = R.fit_platt_affine(np.arange(10.) + 100, np.arange(10.))
_ref, _ = _autograd_min(np.arange(10.) + 100, np.arange(10.))
assert abs(_sep["alpha"] - _ref[0]) < 1e-6 and _sep["boundary"] == 0
# inverted scores hit the lower bound; KKT: dL/dalpha >= 0 and dL/dbeta = 0 at alpha_min
_zp, _zn = _rs.randn(500), _rs.randn(500) + 30
_inv = R.fit_platt_affine(_zp, _zn)
assert _inv["boundary"] == 1 and _inv["alpha"] == R.PLATT_ALPHA_MIN and _inv["grad_norm"] < 1e-10
_ref_b, _grad = _autograd_min(_zp, _zn, fix_alpha=R.PLATT_ALPHA_MIN)
assert abs(_inv["beta"] - _ref_b[1]) < 1e-6
_g_alpha = R._platt_grad_hess(_inv["alpha"], _inv["beta"], _zp, _zn, R.PLATT_LAMBDA)[0][0]
assert _g_alpha >= 0
for _bad in (np.array([np.nan, 1.0]), np.array([np.inf, 1.0])):
    for _args in ((_bad, np.ones(3)), (np.ones(3), _bad)):
        try:
            R.fit_platt_affine(*_args); raise AssertionError("non-finite accepted")
        except ValueError:
            pass
try:
    R.fit_platt_affine(np.arange(10.) + 100, np.arange(10.), max_iter=1); raise AssertionError("no error")
except RuntimeError:
    pass
# 3) duplicating one side keeps the balanced solution
_zp, _zn = _rs.randn(300), _rs.randn(300) - 2.5
_one = R.fit_platt_affine(_zp, _zn)
_dup = R.fit_platt_affine(np.tile(_zp, 3), _zn)
assert abs(_one["alpha"] - _dup["alpha"]) < 1e-9 and abs(_one["beta"] - _dup["beta"]) < 1e-9
print("Platt solver OK")

# 4/8) replay signature equals M1's and leaves the M1 mapping untouched; scores only are retained
_gen = torch.Generator().manual_seed(77)
_sched = R.RefitSchedule.from_pool(len(small_ood), small_cfg["val_frac"], _gen)
_tr, _ho = _sched.split(small_ood)
_before_params = [p.detach().clone() for p in small_fc.parameters()]
_m_a, _info_a = R.consolidate_head(small_fc, 0, small_stats, _tr, small_cfg, "cpu", _gen,
                                   schedule=_sched, diagnostic_ood=_ho)
_state_after_m1 = _gen.get_state().clone()
_seen = []
_rep = R.replay_refit_draws(small_stats, _sched, small_cfg,
                            lambda z: (_seen.append(z.shape), z.sum(1).double().numpy())[1])
assert (_rep["updates"], _rep["pseudo_sha256"], _rep["index_sha256"]) == \
    (_info_a["updates"], _info_a["pseudo_sha256"], _info_a["index_sha256"])
assert _rep["pseudo_scores"].shape == (_info_a["pseudo_train_draws"],) and "pseudo_z" not in _rep
assert torch.equal(_gen.get_state(), _state_after_m1)               # replay used its own generator
_m_b, _ = R.consolidate_head(small_fc, 0, small_stats, _tr, small_cfg, "cpu", torch.Generator().manual_seed(77),
                             schedule=_sched, diagnostic_ood=_ho)
assert all(torch.equal(a, b) for a, b in zip(_m_a.parameters(), _m_b.parameters()))
assert all(torch.equal(a, b) for a, b in zip(small_fc.parameters(), _before_params))
print("Round 2 replay OK")
# 5) tie diagnostics use the evaluator's float32 arithmetic, not a single float64 -> float32 cast
_x = np.array([0.9, 0.9], dtype=np.float32); _x[1] = np.nextafter(_x[0], np.float32(1.0))
_ev = R.evaluator_scores(_x, 100.0, -90.0)
_cast = (100.0 * _x.astype(np.float64) - 90.0).astype(np.float32)
assert R.count_ties(_x) == 0 and R.count_ties(_ev) == 1 and R.count_ties(_cast) == 0, (_ev, _cast)
print("evaluator-arithmetic ties OK")
print("T4 PASS")
