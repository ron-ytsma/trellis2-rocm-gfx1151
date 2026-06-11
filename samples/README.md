# Sample gallery — one crown, every stage of the investigation

> **The .glb files are attached to this repo's Release** (too heavy for git —
> 479 MB total). This page is the index; download individual meshes from the
> Releases page.

All meshes generated from `00-input-crown.webp` (official TRELLIS.2 example
image, 774×774), seed=0, 512³ pipeline, on AMD Radeon 8060S (gfx1151) unless
stated otherwise. "Boundary edges" = edges referenced by exactly one face
(see `tests/mesh_boundary_census.py`); the visible artifacts are small
*closed* hole loops, most boundary edges are invisible zero-width slits.

| # | File | What it shows | Verts / Faces | Boundary edges |
|---|------|---------------|---------------|----------------|
| 00 | `00-input-crown.webp` | The input image. Deliberately adversarial: thin filigree, floating gems, fine detail | — | — |
| 01 | `01-first-success-no-hole-fill.glb` | First successful gfx1151 generation ever (Triton convs). fill_holes silently failed → raw extraction defects: scattered hexagon/triangle holes visible all over | 1.41M / 3.04M | 240,410 |
| 02 | `02-post-hoc-fanfill.glb` | #01 + CPU fan-fill of closed rings only (`tests/fill_small_holes.py`). ~95% of *visible* artifacts gone; open-chain defects remain | 1.42M / 3.08M | 219,678 |
| 03 | `03-pymeshfix-destructive-CAUTIONARY.glb` | ⚠️ What whole-mesh `pymeshfix.repair()` does to a TRELLIS.2 mesh: 99% of geometry destroyed. Never use as fill_holes fallback | 17.8K / 35.6K | 0 (but nothing left) |
| 04 | `04-aero-pure-pytorch-dualgrid.glb` | Independent (pure-PyTorch) dual-grid extraction — same defect pattern → extraction kernels acquitted | 1.22M / 2.50M | 179,021 |
| 05 | `05-explicit-gemm-conv.glb` | rocBLAS explicit_gemm convs (91 min run) — same defect pattern → conv algorithm acquitted | 1.42M / 2.97M | 233,693 |
| 06 | `06-explicit-plus-cumesh-fill.glb` | #05 + patched-CuMesh native fill_holes, first run of the real fill on gfx1151 | 1.42M / 3.00M | 205,861 |
| 07 | `07-bf16-cumesh-fill-DEFAULT-CONFIG.glb` | **The shipped configuration**: bf16 mixed-precision decoder + native CuMesh fill in-pipeline, 8m47s. User-verified ~95% artifact reduction; NaN instrumentation = zero | 1.43M / 3.10M | 223,149 |
| 08 | `08-bf16-second-fill-pass.glb` | #07 + second fill pass (filling unlocks neighbor holes; threshold size irrelevant). No further *visible* change | 1.43M / 3.10M | ~223K |
| 09 | `09-bf16-simplify-finished.glb` | #07 + NVIDIA-style finishing (CuMesh simplify → fill). Decimation collapses ⅔ of boundary defects | 184K / 482K | 76,991 |
| 10 | `10-margin-tau0.1-global-SMOOTH-STYLE.glb` | DECISION_MARGIN_TAU=0.1 (global): smoother, fewer defects, **but fine detail lost** (small gems gone) — a style trade-off, not a fix | 1.15M / 2.33M | 95,699 |
| 11 | `11-margin-tau0.1-decode-scoped-null-result.glb` | Same shift applied only at decode: **no effect** → proof the improvement in #10 came from changed generation, not decision margins | 1.45M / 3.19M | 218,483 |
| 12 | `12-nvidia-reference-textured.glb` | Ground truth from the official HF Space (NVIDIA hardware, same image/seed/512, decimated 500K + textures) | 393K / 486K | 267,796 raw (UV seams) |
| 13 | `13-nvidia-reference-geometry-only.glb` | #12 with textures stripped. **After welding UV-split vertices: 0 boundary edges — fully watertight.** The reference our platform floor is measured against | 238K / 486K | **0** (after weld) |

## The short story the gallery tells

01 → 07: a broken `hipMemcpy2D` in CuMesh (fixed in
[CuMesh PR #35](https://github.com/JeffreyXiang/CuMesh/pull/35)) meant
hole-filling never ran; fixing it removes ~95% of visible artifacts.

04, 05, 11: every suspected kernel acquitted by controlled variation —
the defect pattern survives any single-component swap.

10 vs 11: biasing `> 0` logit decisions helps only when it changes the
*generation* (smoother shape), confirming the residual defects stem from
borderline learned decisions flipping under non-NVIDIA fp16 rounding.

13: NVIDIA output is watertight — the gap is real but characterized,
bounded, and (for kernel-level work) closed.
