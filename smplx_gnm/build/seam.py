"""The seam between SMPL-X's neck and GNM's head (ViSA's rule: SMPL-X keeps its neck, the new head is used only above it).
`choose_ring`: SMPL-X's head is its FLAME region. Rings are taken at a fixed graph distance from that region's border at the base of
the neck; FLAME's neck is made of rings, so these follow real edge loops. The chosen ring is the highest one that stays at least
`below_chin` under the chin at the front. SMPL-X keeps every vertex up to the ring and drops the rest of its head (and its eyeballs).
GNM is then cut along the same ring and its border stitched onto it (assemble.cut_head, assemble.stitch).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import mesh_utils as mu


@dataclasses.dataclass
class Ring:
    k: int                         # graph distance of the ring from the FLAME region's border
    loop: np.ndarray               # SMPL-X vertex indices of the ring, in the kept body's orientation
    keep_v: np.ndarray             # (V,) bool: SMPL-X vertices kept
    keep_f: np.ndarray             # (F,) bool: SMPL-X faces kept
    front_y: float
    back_y: float
    chin_y: float
    axis_c: np.ndarray             # a point on the neck axis (the ring's centroid)
    axis_n: np.ndarray             # the neck axis' direction (the ring plane's normal, pointing to the head)


def choose_ring(v: np.ndarray, f: np.ndarray, head_ids: np.ndarray, chin: np.ndarray, below_chin: float = 0.02,
                ring_k: int | None = None) -> Ring:
    n = len(v)
    is_head = np.zeros(n, bool)
    is_head[head_ids] = True
    head_f = is_head[f].all(1)
    # the FLAME region's border at the neck: head vertices on a face that is not a head face
    border = np.unique(f[~head_f][is_head[f[~head_f]]])
    adj = mu.vertex_adjacency(f[head_f], n)
    hop = mu.hop_distance(adj, border, is_head)
    base_bv = set(np.concatenate(mu.boundary_loops(f)).tolist()) if len(mu.boundary_edges(f)) else set()
    best, diag = None, []
    ks = [ring_k] if ring_k is not None else range(1, int(hop.max()))
    for k in ks:
        keep_v = ~is_head | ((hop >= 0) & (hop <= k))
        keep_f = keep_v[f].all(1)
        loops = mu.boundary_loops(f[keep_f])
        new = [l for l in loops if not (set(l.tolist()) & base_bv)]          # borders the cut made (not SMPL-X's own)
        if len(new) != 1:
            diag.append((k, len(new), None))
            continue
        loop = new[0]
        p = v[loop]
        front_y, back_y = p[np.argmax(p[:, 2]), 1], p[np.argmin(p[:, 2]), 1]
        diag.append((k, 1, round(float(front_y), 4)))
        if ring_k is not None or front_y <= chin[1] - below_chin:
            c = p.mean(0)
            _, _, vt = np.linalg.svd(p - c)
            nrm = vt[2] * np.sign(vt[2][1])            # the ring plane's normal, pointing up to the head
            best = Ring(k, loop, keep_v, keep_f, float(front_y), float(back_y), float(chin[1]), c, nrm)
    choose_ring.diagnostics = dict(chin_y=float(chin[1]), base_boundary_vertices=len(base_bv), rings=diag)
    if best is None:
        raise RuntimeError(f'no closed ring below the chin found in the FLAME region: {choose_ring.diagnostics}')
    return best


def frame(axis_n: np.ndarray):
    """Two unit vectors spanning the ring plane, the first towards the front (+z projected)."""
    e1 = np.array([0.0, 0.0, 1.0]) - axis_n * axis_n[2]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_n, e1)
    return e1, e2


def azimuth_height(p: np.ndarray, ring: Ring):
    e1, e2 = frame(ring.axis_n)
    q = p - ring.axis_c
    return np.arctan2(q @ e2, q @ e1), q @ ring.axis_n


def ring_height_at(az: np.ndarray, ring_az: np.ndarray, ring_h: np.ndarray) -> np.ndarray:
    o = np.argsort(ring_az)
    a, h = ring_az[o], ring_h[o]
    a = np.concatenate([a - 2 * np.pi, a, a + 2 * np.pi])
    h = np.concatenate([h, h, h])
    return np.interp(az, a, h)
