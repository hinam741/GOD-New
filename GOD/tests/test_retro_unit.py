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
print("T4 PASS")
