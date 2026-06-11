# TRELLIS.2 on AMD ROCm (gfx1151 / Strix Halo) — debugging log, patches & tests

Companion package for:

- CuMesh fix PR: https://github.com/JeffreyXiang/CuMesh/pull/35
- Field report on kyuz0/amd-strix-halo-toolboxes#71 (TRELLIS.2 gfx1151 toolbox)
- microsoft/TRELLIS.2 issue on hard-thresholded logit decisions (link TBD)

Hardware: AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151, RDNA 3.5), 109 GB
unified memory, Ubuntu 24.04, kernel 6.18, ROCm 7.2.4 host toolchain, TheRock
torch 2.12 rocm7.13 nightlies in-container.

**Result: full image→3D pipeline working, ~5–9 min per 512³ generation,
~95% of visible mesh artifacts eliminated.** The residual micro-defects are
characterized (not kernel bugs — see docs) and bounded against an NVIDIA
ground-truth reference.

## Contents

### docs/
- `decode-crash-debugging.md` — the full investigation chronicle: the
  decode_latent crash (CuMesh hipMemcpy2D >1M rows + HIP context poisoning),
  the scattered-hexagon-holes hunt (suspect-by-suspect elimination with
  direct kernel unit tests), the NVIDIA watertight comparison, and the
  borderline-logit mechanism behind the residual platform floor.
- `trellis2-rocm-feasibility.md` — prior-art research snapshot (June 2026):
  per-dependency ROCm viability, community forks, links.

### patches/
- `cumesh-io-memcpy2d-fix.patch` — the CuMesh fix (= PR #35): linear memcpy
  for contiguous copies in `CuMesh::init`, row-chunked fallback for the
  genuinely strided path. Unblocks fill_holes/simplify on big meshes on ROCm.
- `server.py` — fully annotated FastAPI server with the complete gfx1151 fix
  stack (drop-in for the toolbox container, see PR #71):
  - FIX 1: FlexGEMM tf32 → ieee (AMD Triton)
  - FIX 2/2b: BiRefNet fp32 cast + ungated `ZhengPeng7/BiRefNet` weights
    (pipeline.json requests gated `briaai/RMBG-2.0`)
  - FIX 3: guarded native CuMesh fill_holes (requires patched CuMesh; do NOT
    fall back to whole-mesh pymeshfix — it destroys these meshes)
  - FIX 4: sparse-structure decoder fp32 (MIOpen fp16 3D-conv NaN)
  - FIX 5: shape SLat decoder bf16 mixed-precision (only MIX_PRECISION_MODULES;
    norms stay fp32; fp32 io) — overflow-safe at fp16 memory cost
  - `pipeline.low_vram = False` (unified-memory boxes; big speedup)
  - `DECISION_MARGIN_TAU` env knob: optional smoothness-vs-detail trade
  - `FLEX_GEMM_ALGO` env knob (Triton algo verified correct on current stacks)
- `Dockerfile.cumesh-fix` — derives the toolbox image with patched CuMesh.

### tests/
- `cumesh_init_repro.py` — 20-line repro of the CuMesh >1M-rows failure +
  context poisoning.
- `flexgemm_conv_correctness.py` — sparse conv vs brute-force reference at
  69K and 1.8M voxels, both algorithms. (Both pass on torch 2.12/triton 3.7
  nightlies: max_err ~1e-3 = fp16 rounding.)
- `mesh_boundary_census.py` — quantifies boundary defects of a GLB
  (boundary edges, component histogram); `--weld` for textured meshes.
- `fetch_nvidia_reference.py` — pulls a same-image/same-seed ground-truth GLB
  from the official HF Space for baseline comparison.
- `fill_small_holes.py` — CPU perimeter-limited fan-fill (CuMesh fill_holes
  semantics, winding-robust); post-processing fallback.

### samples/
The input crown image + all 13 output mesh variants from the investigation,
each labeled with its role in the story (first-success-with-holes, kernel
acquittal runs, the shipped config, the τ style knob, the NVIDIA watertight
reference, and one cautionary pymeshfix exhibit). See `samples/README.md`
for the gallery table with per-mesh census numbers.

## Key takeaways for porters

1. `hipMemcpy2D` silently caps out above ~1M rows on this stack and the
   failure poisons the HIP context — crashes surface far from the cause.
   Grep your deps for `cudaMemcpy2D` before chasing ghosts.
2. fill_holes is load-bearing in TRELLIS.2: raw dual-grid extraction leaves
   thousands of small holes by design; if hole-filling silently fails, output
   looks like "scattered hexagon holes" and the GPU is innocent.
3. Direct kernel unit tests (vs brute-force references) beat end-to-end
   bisection: 30 seconds each, and they acquitted every kernel we suspected.
4. The remaining NVIDIA gap is borderline `> 0` logit decisions flipping
   under different-but-valid fp16 rounding — an architecture-level
   portability hazard, not fixable in kernels. Quantify it; don't chase it.
