"""T1 (+ kiểm tra hàm C1). Chạy: python test_ns_unit.py"""
import sys, warnings
warnings.filterwarnings("ignore")
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch
from backbone.Lora_vit import LinearList
from utils.null_space import old_subspace, null_energy, design_A, NullSpaceState, rng_guard, collect_cov

torch.manual_seed(0)
d = 768
# --- dữ liệu "task cũ": phổ giảm nhanh, năng lượng tập trung trong ~60 hướng
Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
ev = torch.cat([torch.logspace(2, 0, 60, dtype=torch.float64), torch.full((d - 60,), 1e-3, dtype=torch.float64)])
C_old = (Q * ev) @ Q.t()
U = old_subspace(C_old, 0.97)
print("k =", U.shape[1], "(kỳ vọng ≤ 60)")
assert U.shape[1] <= 60 and U.shape[1] > 10
# trực chuẩn
assert torch.allclose(U.t() @ U, torch.eye(U.shape[1], dtype=torch.float64), atol=1e-9)

# --- task mới: một nửa năng lượng trong U, một nửa ngoài U
Q2, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
ev2 = torch.cat([torch.logspace(1, 0, 40, dtype=torch.float64), torch.full((d - 40,), 1e-3, dtype=torch.float64)])
C_new = (Q2 * ev2) @ Q2.t()
rho = null_energy(C_new, U)
print("rho =", rho, "; rho(U=None) =", null_energy(C_new, None))
assert 0 < rho < 1 and null_energy(C_new, None) == 1.0
# rho phải = 1 - tr(U^T C U)/tr(C) và nhận 1 khi C_new nằm hoàn toàn ngoài U
P = torch.eye(d, dtype=torch.float64) - U @ U.t()
assert abs(rho - float(torch.trace(P @ C_new) / torch.trace(C_new))) < 1e-9
assert null_energy(P @ C_new @ P, U) > 1 - 1e-9

# --- thiết kế A
A, n, w = design_A(C_new, U, 16)
print("rank_eff =", n, "; |A U| max =", float((A.double() @ U).abs().max()))
assert n == 16 and float((A.double() @ U).abs().max()) < 1e-6
assert torch.allclose(A @ A.t(), torch.eye(16), atol=1e-5)
# suy biến: C_new nằm trọn trong U -> không còn hướng null
Af, nf, _ = design_A(U @ torch.diag(torch.rand(U.shape[1], dtype=torch.float64) + 1) @ U.t(), U, 16)
print("C_new trong U => rank_eff =", nf)
assert nf == 0 and float(Af.abs().max()) == 0
# mode free: không vuông góc U
Afree, _, _ = design_A(C_new, None, 16, mode="free", rng=np.random.RandomState(0))
print("free |A U| max =", float((Afree.double() @ U).abs().max()))

# --- T1: gộp vào LinearList, không đổi đầu ra trên đầu vào trong không gian con cũ
lin = LinearList(d, d, bias=True, r=16, lora_alpha=1, lora_dropout=0.)
lin.add_task()
lin.eval()
W0 = lin.weight.detach().clone()
lin.ns_begin(A, 1.0 / 16)
assert lin.ns_B is not None and lin.ns_B.requires_grad and lin.ns_A.requires_grad is False
x_probe = torch.randn(4, 197, d)
with torch.no_grad():  # B=0 -> forward giống hệt trước khi mở
    y_before = lin(x_probe, [0])["result"].clone()
lin.ns_B.data.normal_(0, 0.5)  # giả lập B sau huấn luyện
nrm = lin.ns_merge()
assert lin.ns_B is None and lin.ns_A is None and nrm > 0
x_old = (torch.randn(8, U.shape[1], dtype=torch.float64) @ U.t()).float()  # nằm trong span(U)
x_new = (torch.randn(8, d, dtype=torch.float64) @ P.t()).float()  # nằm ngoài (null)
with torch.no_grad():
    y_old_after = lin(x_old, [0])["result"]
lin2 = LinearList(d, d, bias=True, r=16, lora_alpha=1, lora_dropout=0.)
lin2.load_state_dict({k: v for k, v in lin.state_dict().items() if "ns" not in k}, strict=False)
lin2.weight.data.copy_(W0)
lin2.add_task(); lin2.lora_As[0].data.copy_(lin.lora_As[0].data); lin2.lora_Bs[0].data.copy_(lin.lora_Bs[0].data)
with torch.no_grad():
    y_old_before = lin2(x_old, [0])["result"]
    y_new_before = lin2(x_new, [0])["result"]
    y_new_after = lin(x_new, [0])["result"]
rel_old = float((y_old_after - y_old_before).norm() / y_old_before.norm())
rel_new = float((y_new_after - y_new_before).norm() / y_new_before.norm())
print("T1: đổi tương đối trên đầu vào cũ = %.2e ; trên đầu vào ngoài U = %.2e" % (rel_old, rel_new))
assert rel_old < 1e-3 and rel_new > 100 * rel_old

# trạng thái: state + rng_guard
st = NullSpaceState([0, 1])
st.add_task({0: (C_old, 1), 1: (C_old, 1)})
assert st.U(0, 0.97).shape[1] == U.shape[1]
a = torch.rand(1).item()
with rng_guard():
    torch.rand(5); np.random.rand(3)
s1 = torch.rand(1).item()
torch.manual_seed(0); torch.rand(1)
b_ref = torch.rand(1).item()
torch.manual_seed(0); torch.rand(1)
with rng_guard():
    torch.rand(100)
assert torch.rand(1).item() == b_ref
print("rng_guard OK")
print("ALL T1 PASS")
