# TRELLIS.2 on AMD Strix Halo (gfx1151) — Feasibility Research

*Research date: 2026-06-10. Verdict: **feasible, proven on this exact hardware** (Ryzen AI Max+ 395 / Radeon 8060S / gfx1151).*

## Bottom line

An open PR in kyuz0's strix-halo-toolboxes runs the full TRELLIS.2 image→3D
pipeline end-to-end on a Framework Desktop with the same APU as ours:
**~95 s for a 512³ generation** (758K verts / 1.5M faces, GLB/OBJ/STL output),
Fedora 43, ROCm 7.13 via TheRock, with prebuilt Docker images
(`trellis2-gfx1151:latest` and `:v2-torchsparse-sdpa`).

- **The PR (most direct prior art):** https://github.com/kyuz0/amd-strix-halo-toolboxes/pull/71
  (Mar 28 2026, not yet merged, 9/10 test items pass)

## TRELLIS.2 itself

- **Repo:** https://github.com/microsoft/TRELLIS.2 — MIT license.
  Project page: https://microsoft.github.io/TRELLIS.2/
- **Model:** single variant, [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B)
  (4B params, 512³–1536³ output, PBR textures). BF16 safetensors ~8 GB.
  Community GGUF quants: https://huggingface.co/Aero-Ex/Trellis2-GGUF (Q4_K_M ~2.5 GB).
- **Official requirements:** Linux only, NVIDIA ≥24 GB (A100/H100 tested), CUDA 12.4,
  PyTorch 2.6, Python 3.8+. Setup:
  `setup.sh --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm`
- **Custom CUDA extensions:** flash-attn, nvdiffrast, nvdiffrec, CuMesh, O-Voxel, FlexGEMM.
  (v1's spconv/kaolin/diffoctreerast/diff-gaussian-rasterization stack was **dropped**.)
- `ATTN_BACKEND` env var supports fallbacks (xformers officially; community adds `sdpa`).
- No official AMD support; unanswered feature request: https://github.com/microsoft/TRELLIS.2/issues/74

## Per-dependency ROCm/gfx1151 verdict

| Dependency | Verdict | Detail |
|---|---|---|
| **PyTorch** | ✅ Works | Official pytorch.org wheels FAIL on gfx1151 ("HIP error: invalid device function"). Use AMD's gfx1151 nightly index, TheRock builds, repo.radeon.com ROCm 7.2 wheels, or [scottt's wheels](https://github.com/scottt/rocm-TheRock/releases/tag/v6.5.0rc-pytorch). ~103 GB addressable VRAM confirmed ([tinycomputers.io](https://tinycomputers.io/posts/upgrading-rocm-7.0-to-7.2-on-amd-strix-halo-gfx1151.html)) |
| **flash-attn** | ✅ Port exists | Triton backend (`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`) runs on gfx1151; recommended attention in PR #71 (~95 s config). Caveat: 3.7× ViT-attention perf regression since aiter migration ([flash-attention#2392](https://github.com/Dao-AILab/flash-attention/issues/2392)). SDPA via aotriton (experimental gfx1151 in aotriton 0.10b) is the safe fallback |
| **xformers** | ❌ Skip | No usable RDNA/gfx1151 backend; all AMD ports use `ATTN_BACKEND=sdpa` instead |
| **nvdiffrast** | ⚠️ Main blocker | No HIP port of the CUDA rasterizer; no ROCm equivalent of CUDA↔OpenGL interop. Workarounds: stub it (PR #71 — loses realtime preview), OpenGL backend (toastmanAu), or CPU-bounce GL transfer (egore) |
| **nvdiffrec** | ✅ Port exists | HIP-patched builds in toastmanAu/egore (warp-sync mask fixes for 64-wide wavefronts) |
| **CuMesh** | ✅ Port exists | HIP patch script (`cuda::std::tuple`→`rocprim::tuple`, drop `--extended-lambda`); `fill_holes` HIP kernel crashes → pymeshfix CPU fallback |
| **O-Voxel** | ✅ Port exists | HIP kernels from the [Lamothe/TRELLIS.2_rocm](https://github.com/Lamothe/TRELLIS.2_rocm) fork |
| **FlexGEMM** | ⚠️ Partial | Only works with `algo=explicit_gemm` (rocBLAS path) + `allow_tf32=False`; its Triton `tl.dot` kernels produce **incorrect geometry** on gfx1151 |
| **torchsparse** (alt.) | ✅ Works | gather_scatter backend only (implicit_gemm needs CUDA PTX asm); 8× slower than FlexGEMM, degraded meshes — fallback only |
| **MIOpen fp16 3D conv** | ⚠️ Bug | NaN on gfx1151 (missing heuristics) → run sparse-structure decoder in fp32 |

## Prior art repos (in order of relevance to us)

1. **kyuz0 PR #71** — TRELLIS.2 on gfx1151 (our exact chip).
   https://github.com/kyuz0/amd-strix-halo-toolboxes/pull/71
   Working: full 512³ pipeline ~95 s, FastAPI server, Docker images.
   Not working: nvdiffrast preview; 1024_cascade (≈31 min shape + OOM in texture decode).
   Key env: `HSA_XNACK=1`, `PYTORCH_TUNABLEOP_ENABLED=1` (+60% GEMM),
   `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`.
2. **toastmanAu/trellis-2-rocm-comfyui** — TRELLIS.2 **in ComfyUI** on 7900 XTX (gfx1100),
   ROCm 7.2.2 / torch 2.11.0+rocm7.2. GGUF Q4 ~6 GB VRAM / ~30 s shape; BF16 ~16 GB.
   Full patch set (01–05). https://github.com/toastmanAu/trellis-2-rocm-comfyui
3. **egore/comfyui-trellis2-gguf-rocm** — patched ComfyUI GGUF nodes that toastmanAu
   builds on; tested RX 7600 XT, ROCm 7.2. https://github.com/egore/comfyui-trellis2-gguf-rocm
4. **Lamothe/TRELLIS.2_rocm** — fork supplying O-Voxel HIP kernels reused by PR #71.
   https://github.com/Lamothe/TRELLIS.2_rocm
5. **CalebisGross/TRELLIS-AMD** — TRELLIS **v1** on RX 7800 XT, ROCm 7.2.1; ~45 s.
   https://github.com/CalebisGross/TRELLIS-AMD

## ComfyUI angle

ComfyUI on Strix Halo is routine now:

- https://github.com/kyuz0/amd-strix-halo-comfyui-toolboxes — TheRock/ROCm 7 container,
  validated Wan 2.2 / HunyuanVideo 1.5 / Qwen Image; run with `--disable-mmap`
- https://github.com/IgnatBeresnev/comfyui-gfx1151 — Docker w/ flash-attention
- https://github.com/smarttechlabs-projects/strix-halo-comfyui

TRELLIS.2 custom nodes:

- https://github.com/visualbruno/ComfyUI-Trellis2 — most popular; ships **CUDA-only
  prebuilt wheels**, not AMD-usable as-is
- https://github.com/PozzettiAndrea/ComfyUI-TRELLIS2
- https://github.com/Aero-Ex/ComfyUI-Trellis2-GGUF — low-VRAM GGUF variant

All hard-require the CUDA extensions — on AMD, use **egore's patched fork +
toastmanAu's guide**, launch ComfyUI with `--use-pytorch-cross-attention`.

## PyTorch install for gfx1151 (mid-2026)

```bash
# Option A (preferred): AMD's official gfx1151 nightly index (TheRock-based, torch 2.11.0a0+rocm7.x)
pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ --pre torch torchvision torchaudio

# Option B (stable): repo.radeon.com ROCm 7.2 wheels (torch 2.9.1+rocm7.2.0, gfx1100-target, ISA-compatible)
pip install https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl
```

Or skip building entirely: use the `trellis2-gfx1151` Docker images from PR #71.

## Top 3 likely blockers

1. **nvdiffrast** — no HIP port; stub it or route through OpenGL with CPU-bounce.
   Lose GPU-accelerated rasterization/preview; headless needs EGL/Xvfb.
   Texture-baking paths most affected.
2. **High-res texture pipeline** — 1024_cascade OOMs in texture decode even with
   103 GB unified memory (allocator/fp32-upcast pressure); MIOpen fp16 3D-conv NaN
   bug forces fp32 in the structure decoder. **512³ is the reliable operating point.**
3. **Attention/Triton maturity on RDNA 3.5** — FlexGEMM Triton kernels emit wrong
   geometry (must use explicit_gemm); flash-attn Triton has an open 3.7× perf
   regression. Pin versions; set `ATTN_BACKEND` / `FLASH_ATTENTION_TRITON_AMD_ENABLE`
   carefully.

## Other references

- TheRock gfx1151 discussion: https://github.com/ROCm/TheRock/discussions/655
- ROCm 7.0→7.2 upgrade guide for Strix Halo: https://tinycomputers.io/posts/upgrading-rocm-7.0-to-7.2-on-amd-strix-halo-gfx1151.html
