"""Perimeter-limited small-hole filling for dual-grid meshes.

Replicates CuMesh fill_holes(max_hole_perimeter) semantics on CPU:
fan-fill boundary loops whose perimeter is below the threshold, leave
everything else (large openings, non-manifold slits) untouched.

Robust to inconsistent triangle winding (which this extraction has):
boundaries are detected undirectedly (edge used by exactly one face),
and every fill triangle is emitted in BOTH windings so single-sided
renderers can't hide a flipped fill.
"""
from collections import defaultdict

import numpy as np


def fill_small_holes(vertices: np.ndarray, faces: np.ndarray, max_hole_perimeter: float = 3e-2):
    """Return (vertices, faces, n_loops_filled). faces must be (N,3) int."""
    f = faces.astype(np.int64)
    e_all = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e_sorted = np.sort(e_all, axis=1)
    uniq, inv, cnt = np.unique(e_sorted, axis=0, return_inverse=True, return_counts=True)
    boundary = uniq[cnt == 1]
    if len(boundary) == 0:
        return vertices, faces, 0

    adj = defaultdict(list)
    for a, b in boundary:
        adj[a].append(b)
        adj[b].append(a)

    visited = set()
    new_verts = []
    new_faces = []
    base = len(vertices)
    filled = 0
    for start in list(adj):
        if start in visited:
            continue
        # walk a loop; only follow vertices with exactly 2 boundary neighbors
        # (manifold hole rim) — anything else is a slit/junction, leave it
        loop = [start]
        visited.add(start)
        prev, cur = -1, start
        closed = False
        while len(loop) <= 64:
            nbrs = [x for x in adj[cur] if x != prev]
            if len(adj[cur]) != 2 or not nbrs:
                break
            nxt = nbrs[0]
            if nxt == start:
                closed = True
                break
            if nxt in visited:
                break
            visited.add(nxt)
            loop.append(nxt)
            prev, cur = cur, nxt
        if not closed or len(loop) < 3:
            continue
        pts = vertices[loop]
        perimeter = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum()
        if perimeter > max_hole_perimeter:
            continue
        filled += 1
        if len(loop) == 3:
            tris = [[loop[0], loop[1], loop[2]]]
        else:
            ci = base + len(new_verts)
            new_verts.append(pts.mean(axis=0))
            tris = [[loop[i], loop[(i + 1) % len(loop)], ci] for i in range(len(loop))]
        for t in tris:
            new_faces.append(t)
            new_faces.append(t[::-1])  # both windings — see module docstring

    if not new_faces:
        return vertices, faces, 0
    out_v = np.vstack([vertices, np.array(new_verts)]) if new_verts else vertices
    out_f = np.vstack([faces, np.array(new_faces, dtype=faces.dtype)])
    return out_v, out_f, filled


if __name__ == "__main__":
    import sys
    import trimesh

    src, dst = sys.argv[1], sys.argv[2]
    g = list(trimesh.load(src).geometry.values())[0]
    v, f = np.asarray(g.vertices), np.asarray(g.faces)
    v2, f2, n = fill_small_holes(v, f)
    m = trimesh.Trimesh(v2, f2, process=False)
    e = m.edges_sorted
    u, c = np.unique(e, axis=0, return_counts=True)
    print(f"filled {n:,} holes; verts {len(v):,}->{len(v2):,}, faces {len(f):,}->{len(f2):,}, "
          f"bodies={m.body_count}, boundary_edges={int((c == 1).sum()):,}")
    m.export(dst)
    print(f"saved {dst}")
