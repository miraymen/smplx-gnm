"""Small mesh utilities for the build: edges, boundary loops, graph distances, closest points on a triangle mesh."""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


def edges_of(faces: np.ndarray) -> np.ndarray:
    """Directed half-edges (3 F, 2) in face order."""
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)


def boundary_edges(faces: np.ndarray) -> np.ndarray:
    """Half-edges whose opposite half-edge is in no face (the mesh's boundary), oriented as in their face."""
    he = edges_of(faces)
    s = set(map(tuple, he))
    return np.array([e for e in map(tuple, he) if (e[1], e[0]) not in s], np.int64).reshape(-1, 2)


def boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    """The boundary as closed vertex loops, each in its faces' orientation (the loop runs with the mesh on its left)."""
    be = boundary_edges(faces)
    nxt = defaultdict(list)
    for a, b in be:
        nxt[a].append(b)
    used, loops = set(), []
    for a, b in be:
        if (a, b) in used:
            continue
        loop, cur = [a], a
        while True:
            cands = [c for c in nxt[cur] if (cur, c) not in used]
            if not cands:
                break
            c = cands[0]
            used.add((cur, c))
            if c == loop[0]:
                break
            loop.append(c)
            cur = c
        loops.append(np.array(loop, np.int64))
    return loops


def vertex_adjacency(faces: np.ndarray, n: int) -> list[set]:
    adj = [set() for _ in range(n)]
    for a, b in edges_of(faces):
        adj[a].add(b)
        adj[b].add(a)
    return adj


def hop_distance(adj: list[set], sources, allowed: np.ndarray) -> np.ndarray:
    """Graph distance (edges) from `sources` through vertices where `allowed` is True; -1 where unreachable."""
    d = np.full(len(adj), -1, np.int64)
    q = deque()
    for s in sources:
        d[s] = 0
        q.append(s)
    while q:
        u = q.popleft()
        for w in adj[u]:
            if allowed[w] and d[w] < 0:
                d[w] = d[u] + 1
                q.append(w)
    return d


def face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def _closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) (T, 3) to points p (P, 3), all pairs: returns squared distances (P, T) and barycentric
    coordinates (P, T, 3) (Ericson, Real-Time Collision Detection, 5.1.5)."""
    import torch
    ab, ac = b - a, c - a
    ap = p[:, None] - a[None]
    d1, d2 = (ab[None] * ap).sum(-1), (ac[None] * ap).sum(-1)
    bp = p[:, None] - b[None]
    d3, d4 = (ab[None] * bp).sum(-1), (ac[None] * bp).sum(-1)
    cp = p[:, None] - c[None]
    d5, d6 = (ab[None] * cp).sum(-1), (ac[None] * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    eps = 1e-30
    # inside the face
    den = (va + vb + vc).clamp_min(eps)
    v_, w_ = vb / den, vc / den
    u_ = 1 - v_ - w_
    # the six outside regions, overriding in order
    def put(mask, u, v, w):
        nonlocal u_, v_, w_
        u_, v_, w_ = torch.where(mask, u, u_), torch.where(mask, v, v_), torch.where(mask, w, w_)
    one, zero = torch.ones_like(d1), torch.zeros_like(d1)
    tbc = ((d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(eps)).clamp(0, 1)
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), zero, 1 - tbc, tbc)        # edge bc
    tac = (d2 / (d2 - d6).clamp_min(eps)).clamp(0, 1)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - tac, zero, tac)                  # edge ac
    tab = (d1 / (d1 - d3).clamp_min(eps)).clamp(0, 1)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - tab, tab, zero)                  # edge ab
    put((d6 >= 0) & (d5 <= d6), zero, zero, one)                                # vertex c
    put((d3 >= 0) & (d4 <= d3), zero, one, zero)                                # vertex b
    put((d1 <= 0) & (d2 <= 0), one, zero, zero)                                 # vertex a
    q = u_[..., None] * a[None] + v_[..., None] * b[None] + w_[..., None] * c[None]
    return ((p[:, None] - q) ** 2).sum(-1), torch.stack([u_, v_, w_], -1)


def closest_points(points: np.ndarray, v: np.ndarray, f: np.ndarray, chunk: int = 128, device: str | None = None):
    """Closest point on the triangle mesh (v, f) for each point, exact (every triangle, in chunks of points; GPU when there is one):
    (positions (P, 3), distances (P,), face index (P,), barycentric (P, 3))."""
    import torch
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    V = torch.tensor(v, dtype=torch.float64, device=dev)
    F = torch.tensor(np.asarray(f, np.int64), device=dev)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    P = torch.tensor(points, dtype=torch.float64, device=dev)
    tri = np.zeros(len(points), np.int64)
    bary = np.zeros((len(points), 3))
    for s in range(0, len(P), chunk):
        d2, bc = _closest_on_triangles(P[s:s + chunk], a, b, c)
        i = d2.argmin(1)
        tri[s:s + chunk] = i.cpu().numpy()
        bary[s:s + chunk] = bc[torch.arange(len(i), device=dev), i].cpu().numpy()
    cp = np.einsum('pk,pkd->pd', bary, v[np.asarray(f)[tri]])
    return cp, np.linalg.norm(cp - points, axis=1), tri, bary


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising |s R src + t - dst|^2 (Umeyama 1991)."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (xs ** 2).sum(1).mean()
    return float(s), R, md - s * R @ ms
