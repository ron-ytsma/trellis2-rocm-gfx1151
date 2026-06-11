"""Fetch an NVIDIA ground-truth generation from the official TRELLIS.2 HF Space.

Produces a reference GLB for the same input image and seed, generated on
Microsoft's own (NVIDIA) hardware — the apples-to-apples baseline for
quantifying platform-specific output differences.

Usage:
    pip install gradio_client
    python fetch_nvidia_reference.py input.webp output-reference.glb

Requires a HF token in ~/.cache/huggingface/token (Space may queue).
Note: the Space's extract_glb decimates (max 500K faces) and bakes textures;
for topology comparison, weld UV seams first (see mesh_boundary_census.py --weld).
"""
import sys
import shutil

from gradio_client import Client, handle_file

src, dst = sys.argv[1], sys.argv[2]
token = open(__import__("os").path.expanduser("~/.cache/huggingface/token")).read().strip()

c = Client("microsoft/TRELLIS.2", token=token, verbose=False)
c.predict(api_name="/start_session")
c.predict(
    image=handle_file(src),
    seed=0,
    resolution="512",
    api_name="/image_to_3d",
)
glb, _ = c.predict(decimation_target=500_000, texture_size=1024, api_name="/extract_glb")
shutil.copy(glb, dst)
print(f"saved {dst}")
