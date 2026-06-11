"""Minimal repro: CuMesh::init fails with hipErrorInvalidValue above ~1M rows on ROCm.

Run inside a TRELLIS.2 ROCm container (needs cumesh + torch with GPU access):
    python cumesh_init_repro.py

Expected on unpatched CuMesh (gfx1151, ROCm 7.x): n=100000 OK, n=2000000 FAILED
(io.hip:124, error code 1, invalid argument). Independent of HSA_ENABLE_SDMA.
Note the failed call leaves a sticky error on the HIP context — subsequent
unrelated torch CUDA ops then also raise "invalid argument", which is why this
bug surfaces in confusing places downstream (e.g. TRELLIS.2 decode_latent's
SparseTensor.spatial_shape).

Fixed by https://github.com/JeffreyXiang/CuMesh/pull/35.
"""
import torch
import cumesh

for n in [1_000, 100_000, 2_000_000, 5_000_000]:
    v = torch.rand(n, 3, device="cuda", dtype=torch.float32)
    f = torch.randint(0, n, (2 * n, 3), device="cuda", dtype=torch.int32)
    m = cumesh.CuMesh()
    try:
        m.init(v, f)
        torch.cuda.synchronize()
        print(f"n={n}: init OK")
    except Exception as e:
        print(f"n={n}: FAILED — {str(e)[:120]}")
        break  # context is poisoned after failure; later results are meaningless
