# Debugging: decode_latent HIP "invalid argument" crash (2026-06-10)

## ✅ ROOT CAUSE FOUND (diagnostic run with AMD_SERIALIZE_KERNEL=3 + HIP_LAUNCH_BLOCKING=1)
Three-stage failure chain:
1. **CuMesh fill_holes HIP kernel fails**: `/tmp/CuMesh/src/io.hip:133, error code 1
   (invalid argument)` — this is the real gfx1151 bug.
2. Upstream FIX 3 correctly caught it and fell back to pymeshfix — **but the fallback
   itself is broken**: calls `MeshFix.repair(verbose=False)`; current pymeshfix has
   no `verbose` kwarg → fallback raised, hole fill skipped.
3. The CuMesh HIP error **poisons the context** — the next op (`coords.max()` in
   spatial_shape) inherits sticky "invalid argument". Crash site ≠ cause site.

Mesh data itself healthy at crash time: coords (1271844, 4) int32 — real geometry.

**Fix** (server.py FIX 3 reworked): never call CuMesh fill_holes on gfx1151;
go straight to pymeshfix with bare `repair()`.

**Upstream-reportable**: (a) CuMesh io.hip:133 invalid arg on gfx1151,
(b) pymeshfix `verbose=` kwarg bug in PR #71's server.py fallback,
(c) context poisoning makes the crash appear in unrelated code.

## Symptom
Generation via the PR #71 Docker image completes ALL sampling stages, then dies in
`decode_latent` → `SparseTensor.spatial_shape` → `coords[:, 1:].max(0)`:
```
torch.AcceleratorError: CUDA error: invalid argument (hipErrorInvalidValue)
trellis2/pipelines/trellis2_image_to_3d.py:482 → modules/sparse/basic.py:474
```
- Run 1: FLEX_GEMM_ALGO=masked_implicit_gemm_splitk (default) — crash at ~12 min total
- Run 2: FLEX_GEMM_ALGO=explicit_gemm (our FIX 2c) — **same crash** at ~74 min
  → conv algorithm is NOT the culprit. explicit_gemm is also ~8× slower in decode.
- `.tolist()` is a sync point; HIP errors surface asynchronously → the real failing
  kernel is earlier in the decode path (decoder upsample, O-Voxel mesh extraction,
  CuMesh, or a hipBLASLt matmul).

## Why prior art doesn't have this (research, 2026-06-10)
- This exact crash is documented NOWHERE (PR #71, Lamothe, microsoft/TRELLIS.2,
  ComfyUI forks all checked).
- **Lamothe/TRELLIS.2_rocm `rocm` branch was rebased after PR #71 was tested.**
  All 3 current commits postdate the PR (cb09627e 2026-04-26 "Updates for ROCm 7.2.1"
  containing auto-hipified o-voxel kernels; 455e0c7e OpenCV rasterizer bypass;
  d4bfd041 TORCH_DONT_CHECK_COMPILER_ABI). The March state the author tested is gone.
- Dockerfile pins NOTHING (base :latest, 3 repos at HEAD) → our image ≠ author's image.

## Suspects (ordered)
1. **Auto-hipified O-Voxel kernels** from Lamothe cb09627e (hash.hip, rasterize.hip,
   api.hip) — never tested by PR author. Fallback exists: Aero-Ex pure-PyTorch
   `flexible_dual_grid.py` (egore's installer overwrites o_voxel's native version):
   https://raw.githubusercontent.com/Aero-Ex/ComfyUI-Trellis2-GGUF/main/patch/flexible_dual_grid.py
2. **hipBLASLt shape gaps on RDNA3** — documented by toastmanAu as the only known
   "invalid value" in the ecosystem: fix `TORCH_BLAS_PREFER_HIPBLASLT=0` (~5-10% slower
   on affected matmuls).
3. Zero-voxel/empty coords (the PR's MIOpen-NaN failure mode) — we have the fp32 fix,
   and our debug logging now prints coords shape at the sync point to rule this out.

## Diagnostic technique
`AMD_SERIALIZE_KERNEL=3` + `HIP_LAUNCH_BLOCKING=1` → errors surface at the real
launch site instead of the next sync. (Refs: ROCm/TheRock#2707, ROCm/ROCm#3999.)

## Our server.py patch stack (bind-mounted over /app/server.py)
- FIX 2b: force ungated ZhengPeng7/BiRefNet (pipeline.json wants gated briaai/RMBG-2.0)
- FIX 2c: FLEX_GEMM_ALGO env-switchable, default explicit_gemm
- DEBUG: log coords shape/dtype/device at every spatial_shape sync
(upstream fixes 1-4 from the PR are unchanged)

## Follow-up investigation: scattered hexagonal holes (2026-06-10 evening)

After the first successful GLB, user spotted uniform scatter of small holes
(hexagons + missing single triangles) across the whole surface.

Census of output-first.glb (Triton algo, original o-voxel extraction):
- 240,410 boundary edges, 58,930 boundary components
- component sizes: 3 (18,163 = single missing triangles), 2 (16,459 slits),
  6 (5,398 = the user's hexagons ≈ missing vertex fans), 4/5/7/8...
- NOT duplicate-vertex cracks (exact weld: 0 duplicates)
- mostly NOT clean fillable rings (only 3,414 closed small loops; rest are
  open chains/T-junctions) → post-hoc mesh surgery is a losing game
- pymeshfix whole-mesh repair is DESTRUCTIVE: 1.41M verts → 17.8K, 8 bodies → 1.
  Never use it on these meshes. (Also: pymeshfix 0.18.1 has neither
  `repair(verbose=)` nor `.v/.f` — upstream FIX 3 fallback never worked.)

Experiment: swapped Aero-Ex pure-PyTorch flexible_dual_grid over the hipified
o-voxel one (bind-mount) + low_vram=False:
- 13m51s (was 17m25s), valid GLB, different stats (1.22M verts, 13 bodies)
- holes REDUCED (179K boundary edges, 39.7K components) but same pattern
- → dual-grid extraction acquitted as root cause; damage originates UPSTREAM
  (decoder field values), prime suspect = FlexGEMM Triton conv kernels =
  the PR's "wrong geometry on gfx1151" manifesting as sporadic bad SDF cells.

Decisive test in progress: FLEX_GEMM_ALGO=explicit_gemm (rocBLAS) end-to-end
+ Aero dual grid. If hole-free → root cause confirmed; fast Triton algo is
unusable on gfx1151 until FlexGEMM's tl.dot kernels are fixed.

`fill_small_holes.py` (project root): perimeter-limited fan-fill tool
(CuMesh fill_holes semantics, winding-robust, fills both windings). Works as
post-processor but can only fix closed rings (~6% of defects).

## Resolution status (2026-06-10 late evening)

Full suspect elimination completed. Identical micro-defect pattern (~50-58K
boundary components) across: both conv algos, both dual-grid impls, fp16 vs bf16
decoder. NaN instrumentation at the extraction boundary: **nan=0, inf=0** —
decoder outputs are numerically clean. → The boundary-edge census is mostly
INVISIBLE topology noise (zero-width slits, degenerate seams) inherent to
TRELLIS.2 extraction; NVIDIA outputs likely carry it too.

The USER-VISIBLE artifacts correlate with the small CLOSED rings (~3.4-4.6K),
i.e. genuinely open holes — exactly what fill_holes(max_hole_perimeter=3e-2)
exists for. Root cause of visible artifacts: **CuMesh fill_holes never ran**
(hipMemcpy2D >1M rows bug, then two pymeshfix API breaks in the fallback).

Fixed via patched CuMesh (`CuMesh-patched/`, image `trellis2-gfx1151:cumesh-fix`):
hipMemcpy2D → linear/chunked copies in src/io.cu. Verified: init OK at 5M rows,
full fill_holes chain runs natively, ~4.5K loops filled.

Best run so far: **8m47s** (bf16 mixed-precision decoder, low_vram=False, Triton
convs, warm caches) → output-bf16dec.glb. Pending: user eyeball verdict.
If artifacts persist: only untested kernel family = flash-attn Triton backend
(ATTN_BACKEND env; this fork supports xformers/flash_attn/flash_attn_3 — sdpa
would need a small patch to modules/sparse/attention).

bf16 conversion recipe that works (server.py FIX 5): mirror convert_to_fp16 —
convert ONLY MIX_PRECISION_MODULES to bf16, norms stay fp32 (LayerNorm32 casts
internally); set _dec.dtype=torch.bfloat16; feed fp32 input (forward casts back
to input dtype on exit). Naive .bfloat16()/.float() on blocks breaks dtype
contracts (FlexGEMM mixed-dtype compile error / LayerNorm fp32-vs-bf16).
fp32 decoder = OOM (killed the user session: 109 GB box, 1 GB swap at the time).

## Final investigation round (2026-06-11) — case closed

NVIDIA ground truth obtained via the official HF Space (gradio_client, same image,
seed=0, 512): after welding UV seams, **0 boundary edges** — NVIDIA output is
watertight. Our gap is real, but every kernel was acquitted by direct test:
- FlexGEMM sparse conv unit-tested vs brute-force reference at 69K and 1.8M voxels:
  max_err 1e-3 (fp16 rounding), zero bad voxels, both algos. Neighbor hashing clean.
- Decoder contains NO attention layers → flash-attn not in the decode path at all.
- NVIDIA-style finishing (CuMesh simplify→fill) on our mesh: 223K→77K boundary,
  not 0. (CuMesh simplify works on gfx1151 with our patched build.)

Mechanism identified: decoder makes hard `> 0` decisions on learned logits
(to_subdiv child creation ×levels, intersection flags at extraction). Borderline
logits flip under our legitimate-but-different numerics → scattered missing
cells. Experiments:
- Global bias shift tau=0.1: defects halved (223K→96K), BUT changes the
  generation itself (upsample() runs during sampling): smoother + fine detail
  lost (small gems gone). User verdict: "looks better overall, lost details."
- Decode-scoped shift: NO effect (218K) → the improvement was the smoother
  generation, not decode margins. Residual defects = intrinsic to extracting
  complex geometry under non-NVIDIA numerics. **Parked as platform floor.**

Shipped config: bf16 decoder + patched CuMesh fill, tau=0 default,
DECISION_MARGIN_TAU env as an optional smoothness-vs-detail style knob.
Steady-state runtime ~5-9 min per 512³ generation.

## Useful extras found
- Cardboard-box-a/FlexGEMM-rocm — FlexGEMM fork with native HIP kernels (alt backend)
- CalebisGross TRELLIS-AMD documents a HIP rasterizer OOB bug on RDNA3 (Bug 6,
  triHeader misc bounds) — different stage, same family of auto-port bugs.
- TunableOp + Triton caches persist in ./cache/ — sampling drops to ~1.4 s/step warm.
- Timings on our box so far: sampling ~3 min warm; decode is the long pole.
