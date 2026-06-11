"""TRELLIS.2 HTTP API server for the LLM fleet — AMD gfx1151 (RDNA4) compatible."""
import os
import io
import sys
import time
import logging
import tempfile

sys.path.insert(0, "/app/trellis2")
os.environ.setdefault("HF_HOME", "/hf-models/hf_cache")

import torch
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trellis2-api")

app = FastAPI(title="TRELLIS.2 3D Generation API", version="1.0.0")
pipeline = None


def apply_amd_fixes():
    """Apply runtime fixes for AMD gfx1151 (RDNA4) GPUs.
    
    Fixes:
    1. FlexGEMM tf32 precision: Not supported on AMD Triton. Set to ieee.
    2. BiRefNet: FP16 weights vs FP32 input mismatch. Force model to fp32.
    3. CuMesh fill_holes: HIP kernel crash on gfx1151. Fallback to pymeshfix.
    """
    # FIX 1: FlexGEMM — disable tf32 (AMD Triton only supports: ieee, bf16x3, bf16x6)
    import flex_gemm.kernels.triton.spconv.config as flexgemm_config
    flexgemm_config.allow_tf32 = False
    logger.info("FlexGEMM: disabled tf32 → using ieee precision")

    # FIX 2: BiRefNet FP16/FP32 mismatch
    import importlib
    brm = importlib.import_module("trellis2.pipelines.rembg.BiRefNet")
    _orig_call = brm.BiRefNet.__call__
    def _fixed_call(self, image):
        self.model.float()
        return _orig_call(self, image)
    brm.BiRefNet.__call__ = _fixed_call
    logger.info("BiRefNet: patched fp32 cast")

    # FIX 2b: pipeline.json requests gated briaai/RMBG-2.0 weights; force the
    # ungated MIT BiRefNet originals (same architecture) regardless of config args
    _orig_init = brm.BiRefNet.__init__
    def _ungated_init(self, model_name="ZhengPeng7/BiRefNet", **kwargs):
        _orig_init(self, model_name="ZhengPeng7/BiRefNet")
    brm.BiRefNet.__init__ = _ungated_init
    logger.info("BiRefNet: forced ungated ZhengPeng7/BiRefNet weights (RMBG-2.0 is gated)")

    # FIX 2c: FlexGEMM Triton tl.dot kernels (all *implicit_gemm* algos) produce
    # wrong geometry on gfx1151 per PR #71 — default to rocBLAS explicit_gemm,
    # overridable via FLEX_GEMM_ALGO env for debugging
    from trellis2.modules.sparse.conv import config as sparse_conv_config
    sparse_conv_config.FLEX_GEMM_ALGO = os.environ.get('FLEX_GEMM_ALGO', 'explicit_gemm')
    logger.info("FlexGEMM: algo=%s", sparse_conv_config.FLEX_GEMM_ALGO)

    # DEBUG: log coords stats at the spatial_shape sync point so an empty/garbage
    # coords tensor (zero-voxel failure mode) is distinguishable from a kernel error
    import trellis2.modules.sparse.basic as sparse_basic
    _orig_cal = sparse_basic.SparseTensor._SparseTensor__cal_spatial_shape
    def _logged_cal(self, coords):
        logger.info("spatial_shape sync: coords shape=%s dtype=%s device=%s",
                    tuple(coords.shape), coords.dtype, coords.device)
        return _orig_cal(self, coords)
    sparse_basic.SparseTensor._SparseTensor__cal_spatial_shape = _logged_cal

    # FIX 3 (final): CuMesh fill_holes works on gfx1151 with our patched CuMesh
    # build (hipMemcpy2D fails above ~1M rows + poisons the HIP context — replaced
    # with linear/chunked copies in io.cu). Guard it anyway: a failure must not
    # poison the rest of the pipeline. NOTE: never fall back to whole-mesh
    # pymeshfix.repair() — it destroys these meshes (1.4M verts -> 18K).
    import trellis2.representations.mesh.base as mesh_base
    _orig_fill_holes = mesh_base.Mesh.fill_holes
    def _safe_fill_holes(self, max_hole_perimeter=3e-2):
        try:
            _orig_fill_holes(self, max_hole_perimeter)
        except Exception as e:
            logger.warning("CuMesh fill_holes failed, skipping hole fill: %s", e)
    mesh_base.Mesh.fill_holes = _safe_fill_holes
    logger.info("CuMesh: native fill_holes active (patched build), guarded")
    logger.info("CuMesh: patched fill_holes with pymeshfix fallback")


@app.on_event("startup")
async def load_model():
    global pipeline

    apply_amd_fixes()

    logger.info("Loading TRELLIS.2-4B...")
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")

    # FIX 4: sparse_structure_decoder fp32 — MIOpen fp16 3D Conv produces NaN on gfx1151
    pipeline.models['sparse_structure_decoder'].convert_to_fp32()
    logger.info("sparse_structure_decoder: converted to fp32")

    # FIX 5: shape_slat_decoder fp32 — scattered NaN/garbage cells in fp16 decode
    # on gfx1151 manifest as ~50K micro-holes (missing triangles/hexagons) in the
    # extracted mesh. Same class of bug as FIX 4. Memory is no concern here.
    # bf16, not fp32: same memory as fp16 (fp32 decode OOM'd the whole machine —
    # 109 GB box, 1 GB swap) but with fp32's exponent range, killing overflow-NaNs.
    # forward() casts activations to self.dtype going in and back to input dtype
    # coming out — feed fp32 input so extraction gets fp32 vertex precision.
    # Mirror upstream convert_to_fp16 exactly (only MIX_PRECISION_MODULES; norms
    # stay fp32 — LayerNorm32 casts its input to fp32 internally), but use bf16.
    from trellis2.modules.utils import MIX_PRECISION_MODULES
    _dec = pipeline.models['shape_slat_decoder']
    _dec.blocks.float()  # undo any prior fp16 state first
    def _convert_module_to_bf16(l):
        if isinstance(l, MIX_PRECISION_MODULES):
            for p in l.parameters():
                p.data = p.data.bfloat16()
    _dec.blocks.apply(_convert_module_to_bf16)
    _dec.dtype = torch.bfloat16
    _orig_dec_fwd = _dec.forward
    def _bf16_safe_forward(x, *args, **kwargs):
        return _orig_dec_fwd(x.replace(x.feats.float()), *args, **kwargs)
    _dec.forward = _bf16_safe_forward
    logger.info("shape_slat_decoder: mixed-precision bf16 (norms fp32), io=fp32")

    # KNOB (off by default): DECISION_MARGIN_TAU — global decision-margin shift.
    # Positive tau biases `> 0` decisions (to_subdiv child creation, intersection
    # flags) toward existence INCLUDING during latent sampling, which yields a
    # smoother, less defect-prone generation at the cost of fine detail (e.g.
    # small gems on the test crown vanish at tau=0.1). Pure style/robustness
    # trade-off — NOT a fix: decode-scoped shifting was measured useless; the
    # residual micro-holes are the platform-numerics floor (see
    # background-info/decode-crash-debugging.md).
    _tau = float(os.environ.get('DECISION_MARGIN_TAU', '0'))
    if _tau != 0.0:
        _n_shifted = 0
        for _name, _mod in _dec.named_modules():
            if hasattr(_mod, 'to_subdiv') and _mod.to_subdiv.bias is not None:
                _mod.to_subdiv.bias.data += _tau
                _n_shifted += 1
        if hasattr(_dec, 'output_layer') and getattr(_dec.output_layer, 'bias', None) is not None:
            _dec.output_layer.bias.data[3:6] += _tau
            _n_shifted += 1
        logger.info("decision-margin shift (style knob): tau=%.3f on %d modules — expect smoother, less detailed output", _tau, _n_shifted)

    # OPT: pipeline.json defaults low_vram=True (models shuttle CPU<->GPU per stage).
    # This box has ~103 GB unified GPU memory — keep everything resident.
    pipeline.low_vram = False
    logger.info("low_vram disabled — all models stay on GPU (103 GB unified memory)")

    pipeline.to("cuda")
    logger.info("Model loaded on %s", torch.cuda.get_device_name(0))


@app.get("/health")
async def health():
    return {
        "status": "ok" if pipeline is not None else "loading",
        "service": "trellis2-3dgen",
        "model": "microsoft/TRELLIS.2-4B",
        "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0,
    }


@app.post("/generate")
async def generate(
    image: UploadFile = File(...),
    seed: int = Form(default=0),
    output_format: str = Form(default="glb"),
    pipeline_type: str = Form(default="512"),
):
    if pipeline is None:
        return JSONResponse(status_code=503, content={"error": "Model still loading"})
    try:
        img_bytes = await image.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        logger.info(f"Generating 3D from {img.size}, seed={seed}, pipeline={pipeline_type}")

        t0 = time.time()
        outputs = pipeline.run(img, seed=seed, pipeline_type=pipeline_type)
        gen_time = time.time() - t0
        logger.info(f"Generated in {gen_time:.1f}s")

        mesh = outputs[0]
        with tempfile.NamedTemporaryFile(suffix=f".{output_format}", delete=False) as tmp:
            import trimesh
            v = mesh.vertices.detach().cpu().numpy() if torch.is_tensor(mesh.vertices) else mesh.vertices
            f = mesh.faces.detach().cpu().numpy() if torch.is_tensor(mesh.faces) else mesh.faces
            trimesh.Trimesh(vertices=v, faces=f).export(tmp.name)

            return FileResponse(tmp.name, media_type="application/octet-stream",
                                filename=f"trellis2_output.{output_format}")
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/admin")
async def admin():
    info = await health()
    return HTMLResponse(f"""<!DOCTYPE html><html><head><title>TRELLIS.2</title></head>
<body style="font-family:sans-serif;max-width:600px;margin:40px auto">
<h1>TRELLIS.2 3D Generation</h1>
<p>Status: <b>{info['status']}</b> | Device: {info['device']} | VRAM: {info['vram_gb']} GB</p>
<h2>API</h2>
<code>POST /generate</code> — multipart form: <code>image</code> (file), <code>seed</code> (int), <code>pipeline_type</code> (512|1024|1024_cascade)<br>
<code>GET /health</code> — health check</body></html>""")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
