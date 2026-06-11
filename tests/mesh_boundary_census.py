"""Boundary-defect census for a GLB mesh.

Counts boundary edges (edges referenced by exactly one face) and groups them
into connected components with a size histogram. This is the metric used to
quantify the scattered micro-hole defects of TRELLIS.2 meshes on ROCm.

Usage:
    python mesh_boundary_census.py mesh.glb [--weld]

--weld merges vertices by position first (use for textured GLBs, whose UV
seams split vertices and would otherwise inflate the count — the NVIDIA
reference from the official HF Space reads 267K boundary edges raw but is
fully watertight after welding).
"""
import sys
import collections

import numpy as np
import networkx as nx
import trimesh


def census(path, weld=False):
    g = list(trimesh.load(path).geometry.values())[0]
    v, f = np.asarray(g.vertices), np.asarray(g.faces).astype(np.int64)
    print(f"{path}: {len(v):,} verts, {len(f):,} faces, bodies={g.body_count}")
    if weld:
        key = np.round(v / 1e-6).astype(np.int64)
        uv, inverse = np.unique(key, axis=0, return_inverse=True)
        f = inverse[f]
        keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        f = f[keep]
        print(f"after weld: {len(uv):,} verts ({len(v)-len(uv):,} were UV-splits)")
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    boundary = u[c == 1]
    print(f"boundary edges: {len(boundary):,}")
    if len(boundary):
        G = nx.Graph()
        G.add_edges_from(boundary)
        comps = list(nx.connected_components(G))
        hist = collections.Counter(len(x) for x in comps)
        print(f"boundary components: {len(comps):,}; size histogram: {hist.most_common(8)}")
        # size-3 components ~ missing single triangles; size-6 ~ missing vertex fans


if __name__ == "__main__":
    census(sys.argv[1], weld="--weld" in sys.argv)
