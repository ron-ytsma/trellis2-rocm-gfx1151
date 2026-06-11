"""FlexGEMM sparse submanifold conv correctness test vs a brute-force reference.

Verifies both FLEX_GEMM_ALGO paths (Triton masked_implicit_gemm_splitk and
rocBLAS explicit_gemm) on a surface-like sparse voxel set, at small (64^3,
~69K voxels) and production (512^3, ~1.8M voxels) scales.

Run inside a TRELLIS.2 ROCm container:
    SPARSE_CONV_BACKEND=flex_gemm PYTHONPATH=/app/trellis2 python flexgemm_conv_correctness.py

Result on gfx1151 / torch 2.12 + triton 3.7 rocm nightlies (2026-06):
both algorithms max_err ~1e-3 (plain fp16 rounding), zero voxels with
err > 0.1 — i.e. the "wrong geometry on gfx1151" issue reported in early
2026 appears FIXED on current stacks.
"""
import torch
import trellis2.modules.sparse as sp
from trellis2.modules.sparse.conv import config as cfg

torch.manual_seed(0)


def reference_conv(coords3, feats, W, G):
    """Brute-force submanifold 3x3x3 conv via sorted-key neighbor lookup (fp32)."""
    key = coords3[:, 0].long() * G * G + coords3[:, 1].long() * G + coords3[:, 2].long()
    order = torch.argsort(key)
    skey = key[order]
    n, C = feats.shape
    ref = torch.zeros(n, W.shape[0], device="cuda")
    for kd in range(3):
        for kh in range(3):
            for kw in range(3):
                nbc = coords3.long() + torch.tensor([kd - 1, kh - 1, kw - 1], device="cuda")
                valid = ((nbc >= 0) & (nbc < G)).all(dim=1)
                nbkey = nbc[:, 0] * G * G + nbc[:, 1] * G + nbc[:, 2]
                pos = torch.searchsorted(skey, nbkey).clamp(max=n - 1)
                found = valid & (skey[pos] == nbkey)
                src = torch.zeros(n, C, device="cuda")
                src[found] = feats.float()[order[pos[found]]]
                ref += src @ W[:, kd, kh, kw, :].float().T
    return ref


def run_case(name, coords3, G, C=32):
    n = coords3.shape[0]
    coords = torch.cat(
        [torch.zeros(n, 1, dtype=torch.int32, device="cuda"), coords3], dim=1
    )
    feats = torch.randn(n, C, device="cuda", dtype=torch.float16)
    conv = sp.SparseConv3d(C, C, 3, bias=False).cuda().half()
    ref = reference_conv(coords3, feats, conv.weight.data, G)
    print(f"[{name}] voxels={n:,}")
    for algo in ["masked_implicit_gemm_splitk", "explicit_gemm"]:
        cfg.FLEX_GEMM_ALGO = algo
        x = sp.SparseTensor(feats, coords)  # fresh tensor -> fresh neighbor cache
        out = conv(x).feats.float()
        err = (out - ref).abs().max(dim=1)[0]
        bad = (err > 0.1).sum().item()
        print(
            f"  {algo}: max_err={err.max().item():.4f} "
            f"mean_err={err.mean().item():.6f} voxels_err>0.1: {bad} ({100*bad/n:.4f}%)"
        )


# Case 1: random voxels in 64^3
G = 64
coords3 = torch.unique(
    torch.randint(0, G, (80_000, 3), dtype=torch.int32, device="cuda"), dim=0
)
run_case("random 64^3", coords3, G)

# Case 2: spherical shell at 512^3 (~1.8M voxels — production decode regime)
G = 512
idx = torch.arange(G, device="cuda")
zz, yy, xx = torch.meshgrid(idx, idx, idx, indexing="ij")
r = ((xx - 256.0) ** 2 + (yy - 256.0) ** 2 + (zz - 256.0) ** 2).sqrt()
mask = (r > 200) & (r < 203.5)
coords3 = torch.stack([zz[mask], yy[mask], xx[mask]], dim=1).int()
run_case("shell 512^3", coords3, G)
