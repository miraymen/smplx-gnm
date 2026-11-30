"""Cut, weld and blend: the merged model's topology and per-vertex bases.

Vertex sets of the merged model: SMPL-X's kept body ("body", up to and including the seam ring) then GNM's kept vertices ("head":
the skin above the ring and every inner part). One strip of faces joins the ring to GNM's new skin border.

Over a band above the seam, GNM's skin is blended to SMPL-X's behaviour, with two ramps of the height above the ring:
  a(v): SMPL-X's influence (its shape blend shapes, pose correctives and skinning weights, transferred from the closest point on its
        head), 1 at the seam down to 0 at `band_a` above it; (1 - a) is GNM's own (its skinning remapped to SMPL-X's joints, its pose
        correctives, and the head-follow translation with SMPL-X's head joint);
  b(v): GNM's identity and expression deltas, 0 at the seam up to 1 at `band_b` above it, so neither moves the weld.
Every inner part (eyes, teeth, gums, tongue, mouth) has a = 0, b = 1.
"""
from __future__ import annotations

import numpy as np

from . import mesh_utils as mu, seam, sources


def smootherstep(x):
    """0 -> 1 with zero first and second derivatives at both ends: a blend weighted by it joins the two surfaces with matching
    tangents (and curvature) at the band's ends."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def clip_border_ears(g, keep_g, keep_gf, border):
    """Remove the 'ears' of GNM's cut border: a kept face with two edges on the border (its middle vertex has no other face). Laid
    onto the ring's straight edges, such a face would have no area. Repeats until there are none; returns the new masks and loop."""
    keep_g, keep_gf, loop = keep_g.copy(), keep_gf.copy(), list(int(v) for v in border)
    tri = g.triangles
    removed = 0
    changed = True
    while changed and len(loop) > 3:
        changed = False
        kf = np.where(keep_gf)[0]
        face_of = {}
        for fi in kf:
            face_of.setdefault(frozenset(int(x) for x in tri[fi]), fi)
        for j in range(len(loop)):
            a_, b_, c_ = loop[j - 1], loop[j], loop[(j + 1) % len(loop)]
            fi = face_of.get(frozenset((a_, b_, c_)))
            if fi is not None:
                keep_gf[fi] = False
                keep_g[b_] = False
                loop.pop(j)
                removed += 1
                changed = True
                break
    return keep_g, keep_gf, np.array(loop), removed


def stitch(m: sources.SMPLX, ring: seam.Ring, gv: np.ndarray, g, keep_g, keep_gf, border, log=print):
    """Merged vertices and faces with no strip: GNM's border is laid onto SMPL-X's ring. Every GNM border vertex is projected onto
    the ring's polyline; the one nearest each ring vertex is merged into it, the others become points on the ring's edges (spaced by
    GNM's own arc length between the merged ones), and the SMPL-X face under each ring edge is split into a fan through those
    points. Both sides then share one boundary; the points on the ring's edges stay on them in every pose and shape (the model puts
    them at the same fraction of the posed edge).
    Returns the index maps, the faces, and the seam points (merged vertex, ring vertex a, ring vertex b, fraction t)."""
    keep_g, keep_gf, border, n_ears = clip_border_ears(g, keep_g, keep_gf, border)
    body_ids = np.where(ring.keep_v)[0]
    nb = len(body_ids)
    b_map = -np.ones(len(m.v_template), np.int64)
    b_map[body_ids] = np.arange(nb)
    pa = m.v_template[ring.loop]
    la = b_map[ring.loop]
    # both loops in the same direction around the neck
    def directed(loop, p):
        az, _ = seam.azimuth_height(p, ring)
        return (loop[::-1], p[::-1]) if np.sum(np.diff(np.unwrap(az))) < 0 else (loop, p)
    la, pa = directed(la, pa)
    lbg, pb = directed(np.asarray(border), gv[border])
    na, nbv = len(la), len(lbg)
    # each border vertex's position along the ring polyline: s = segment index + fraction
    A, Bn = pa, np.roll(pa, -1, 0)
    d = Bn - A
    tt = np.clip(np.einsum('psd,sd->ps', pb[:, None] - A[None], d) / (d * d).sum(1)[None], 0, 1)
    proj = A[None] + tt[..., None] * d[None]
    dist = np.linalg.norm(pb[:, None] - proj, axis=2)
    seg = dist.argmin(1)
    s = seg + tt[np.arange(nbv), seg]
    # start the border at the vertex nearest ring vertex 0, unwrap and make the positions monotone along the border
    s0 = int(np.argmin(np.minimum(s, na - s)))
    order = np.roll(np.arange(nbv), -s0)
    su = np.unwrap(s[order] * 2 * np.pi / na) * na / (2 * np.pi)
    su = su - su[0] + (s[order][0] if s[order][0] < na / 2 else s[order][0] - na)
    su = np.maximum.accumulate(su)
    # the border vertex merged into each ring vertex i: the one whose position is nearest i (strictly increasing along the border)
    pick = []
    for i in range(na):
        j = int(np.argmin(np.abs(su - i)))
        if pick and j <= pick[-1]:
            j = pick[-1] + 1
        pick.append(j)
    assert pick[-1] < nbv and len(set(pick)) == na, 'the border is too sparse for the ring'
    merged = {int(lbg[order[j]]): int(la[i]) for i, j in enumerate(pick)}      # GNM vertex -> ring vertex
    # the other border vertices: on ring edge (i, i+1), by arc length along GNM's border between the two merged vertices
    seam_pts = []
    for i in range(na):
        j0, j1 = pick[i], (pick[i + 1] if i + 1 < na else pick[0] + nbv)
        idx = [int(lbg[order[k % nbv]]) for k in range(j0, j1 + 1)]              # GNM vertex ids along the border
        P = gv[np.array(idx)]
        cl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        for k in range(1, len(idx) - 1):
            seam_pts.append((int(idx[k]), i, float(cl[k] / cl[-1])))
    keep_head = keep_g.copy()
    for gi in merged:
        keep_head[gi] = False
    head_ids = np.where(keep_head)[0]
    h_map = -np.ones(len(gv), np.int64)
    h_map[head_ids] = nb + np.arange(len(head_ids))
    for gi, bi in merged.items():
        h_map[gi] = bi
    body_f = b_map[m.faces[ring.keep_f]]
    head_f = h_map[g.triangles[keep_gf]]
    assert (head_f >= 0).all() and (body_f >= 0).all()
    # split the SMPL-X face under each ring edge into a fan through the edge's seam points
    by_edge = {}
    for gi, i, t_ in seam_pts:
        by_edge.setdefault(i, []).append((t_, int(h_map[gi])))
    edge_face = {}
    for fi, f in enumerate(body_f):
        for k in range(3):
            edge_face[(int(f[k]), int(f[(k + 1) % 3]))] = (fi, int(f[(k + 2) % 3]))
    drop, fans = [], []
    for i in range(na):
        a_, b_ = int(la[i]), int(la[(i + 1) % na])
        chain = [a_] + [v for _, v in sorted(by_edge.get(i, []))] + [b_]
        if len(chain) == 2:
            continue
        if (a_, b_) in edge_face:
            fi, q = edge_face[(a_, b_)]
            fans += [(chain[k], chain[k + 1], q) for k in range(len(chain) - 1)]
        elif (b_, a_) in edge_face:
            fi, q = edge_face[(b_, a_)]
            fans += [(chain[k + 1], chain[k], q) for k in range(len(chain) - 1)]
        else:
            raise RuntimeError(f'no SMPL-X face under ring edge {i}')
        drop.append(fi)
    keep_bf = np.ones(len(body_f), bool)
    keep_bf[drop] = False
    body_f = np.concatenate([body_f[keep_bf], np.array(fans, np.int64).reshape(-1, 3)])
    faces = np.concatenate([body_f, head_f], 0)
    V = np.concatenate([m.v_template[body_ids], gv[head_ids]], 0)
    sv = np.array([h_map[gi] for gi, _, _ in seam_pts])
    sa = np.array([la[i] for _, i, _ in seam_pts])
    sb = np.array([la[(i + 1) % na] for _, i, _ in seam_pts])
    st = np.array([t_ for _, _, t_ in seam_pts], np.float32)
    V[sv] = (1 - st[:, None]) * V[sa] + st[:, None] * V[sb]
    log(f'stitch: {n_ears} corner faces clipped off GNM\'s border; {nb} body + {len(head_ids)} head vertices; GNM border {nbv} vertices: {na} merged into the ring, {len(sv)} on its '
        f'edges; {len(drop)} SMPL-X faces split into {len(fans)}; border distance to the ring before laying it on: median '
        f'{np.median(dist.min(1)) * 1000:.1f} mm, max {dist.min(1).max() * 1000:.1f} mm')
    return dict(V=V, faces=faces, nb=nb, body_ids=body_ids, head_ids=head_ids, n_body_f=len(body_f), n_head_f=len(head_f), n_strip=0,
                ring=la, border=np.concatenate([la, sv]), b_map=b_map, h_map=h_map, seam_v=sv, seam_a=sa, seam_b=sb, seam_t=st,
                n_fans=len(fans), merged=merged, keep_bf=keep_bf, keep_g=keep_g, keep_gf=keep_gf, ears_clipped=n_ears, fans=np.array(fans, np.int64).reshape(-1, 3),
                border_to_ring_mm=dict(median=round(float(np.median(dist.min(1)) * 1000), 2), max=round(float(dist.min(1).max() * 1000), 2)))


def cut_head(gv: np.ndarray, g, ring: seam.Ring, ring_xyz: np.ndarray, margin: float = 0.008, log=print):
    """Which GNM vertices / faces to keep. The exterior skin is cut along the ring (a vertex goes when it lies below the ring at its
    azimuth and out near the neck's surface); GNM's interior (mouth, throat, teeth, tongue, eyes) is never cut."""
    skin = g.group('skin')
    az, h = seam.azimuth_height(gv, ring)
    raz, rh = seam.azimuth_height(ring_xyz, ring)
    ring_h = seam.ring_height_at(az, raz, rh)
    q = gv - ring.axis_c
    radial = np.linalg.norm(q - np.outer(q @ ring.axis_n, ring.axis_n), axis=1)
    rq = ring_xyz - ring.axis_c
    ring_r = np.linalg.norm(rq - np.outer(rq @ ring.axis_n, ring.axis_n), axis=1)
    r_at = np.interp(az, *[np.concatenate([x - 2 * np.pi, x, x + 2 * np.pi]) if i == 0 else np.concatenate([x, x, x])
                           for i, x in enumerate((raz[np.argsort(raz)], ring_r[np.argsort(raz)]))])
    outer = radial > 0.6 * r_at
    drop = skin & (h <= ring_h + margin) & outer             # GNM ends `margin` above the ring: a strip of well-shaped triangles
    # whatever is cut off below the ring (GNM's lower neck, skin pieces left hanging under it) goes too: keep only the skin component
    # connected to the face
    keep_v = ~drop
    keep_f = keep_v[g.triangles].all(1)
    skin_f = keep_f & skin[g.triangles].all(1)
    adj = mu.vertex_adjacency(g.triangles[skin_f], len(gv))
    seed = int(np.where(g.group('skin_exterior') & keep_v)[0][np.argmax(gv[g.group('skin_exterior') & keep_v][:, 2])])  # nose tip
    reach = mu.hop_distance(adj, [seed], skin & keep_v) >= 0
    keep_v = ~skin | reach
    keep_f = keep_v[g.triangles].all(1)
    skin_f = keep_f & skin[g.triangles].all(1)
    loops = mu.boundary_loops(g.triangles[skin_f])
    def ring_score(l):
        if len(l) < 20:
            return np.inf
        a_, hh = seam.azimuth_height(gv[l], ring)
        return np.abs(hh - seam.ring_height_at(a_, raz, rh)).mean()
    border = min(loops, key=ring_score)
    others = [l for l in loops if l is not border]
    log(f'GNM cut: {int((~keep_v).sum())} skin vertices below the ring removed, {int(keep_v.sum())} kept; neck border '
        f'{len(border)} vertices (mean {ring_score(border) * 1000:.1f} mm from the ring\'s height); other skin borders '
        f'(GNM\'s own openings): {[len(l) for l in others]}')
    return keep_v, keep_f, border, others


def heights_above_ring(p: np.ndarray, ring: seam.Ring, ring_xyz: np.ndarray) -> np.ndarray:
    az, h = seam.azimuth_height(p, ring)
    raz, rh = seam.azimuth_height(ring_xyz, ring)
    return h - seam.ring_height_at(az, raz, rh)


def skin_borders(V, faces, skin_faces_mask):
    loops = mu.boundary_loops(faces[skin_faces_mask])
    return loops


def transfer_from_smplx(points: np.ndarray, m: sources.SMPLX, face_mask: np.ndarray):
    """For each point: the closest point on SMPL-X's surface (faces in face_mask), and SMPL-X's attributes interpolated there:
    shapedirs (P, 3, 300), posedirs (P, 3, 486), weights (P, 55) with the jaw and eye weights moved to the head joint, uv (P, 2)."""
    fidx = np.where(face_mask)[0]
    _, d, tri, bary = mu.closest_points(points, m.v_template, m.faces[fidx])
    F = m.faces[fidx[tri]]
    interp = lambda A: np.einsum('pk,pk...->p...', bary, A[F])
    W = interp(m.weights)
    W[:, sources.HEAD] += W[:, sources.JAW] + W[:, sources.LEFT_EYE] + W[:, sources.RIGHT_EYE]
    W[:, [sources.JAW, sources.LEFT_EYE, sources.RIGHT_EYE]] = 0
    W /= W.sum(1, keepdims=True)
    # UVs through SMPL-X's per-face uv indices
    ft = m.ft[fidx[tri]]
    uv = np.einsum('pk,pkd->pd', bary, m.vt[ft])
    return dict(dist=d, shapedirs=interp(m.shapedirs), posedirs=interp(m.posedirs), weights=W, uv=uv, faces=F, bary=bary,
                point=interp(m.v_template))


def gnm_weights_on_smplx(g, head_ids) -> np.ndarray:
    """GNM's skinning (4 joints) on SMPL-X's 55: neck -> 12, head -> 15, left_eye -> 23, right_eye -> 24."""
    target = {'neck': sources.NECK, 'head': sources.HEAD, 'left_eye': sources.LEFT_EYE, 'right_eye': sources.RIGHT_EYE}
    W = np.zeros((len(head_ids), sources.NUM_SMPLX_JOINTS))
    for j, n in enumerate(g.joint_names):
        W[:, target[n]] += g.skinning[j, head_ids]
    return W / W.sum(1, keepdims=True)


def smplx_lbs(m: sources.SMPLX, betas: np.ndarray, full_pose: np.ndarray) -> np.ndarray:
    """SMPL-X's own forward pass (shape + pose correctives + skinning), for the jaw map; full_pose (55, 3) axis-angle."""
    vs = m.v_template + np.einsum('vdk,k->vd', m.shapedirs[..., :len(betas)], betas)
    J = m.J_regressor @ vs
    R = sources.rodrigues(full_pose)
    feat = (R[1:] - np.eye(3)).reshape(-1)
    vp = vs + np.einsum('vdk,k->vd', m.posedirs, feat)
    return sources.lbs_np(vp, J, m.parents, R, m.weights)


JAW_FEATURES = ('x', 'y', 'z', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz', 'xxx')


def jaw_features(theta: np.ndarray) -> np.ndarray:
    x, y, z = theta[..., 0], theta[..., 1], theta[..., 2]
    return np.stack([x, y, z, x * x, y * y, z * z, x * y, x * z, y * z, x * x * x], -1)


def fit_jaw_map(m: sources.SMPLX, g, gv_head: np.ndarray, head_ids, exp_basis_head_b: np.ndarray, corr: dict, lower_idx: np.ndarray,
                ext_mask_head: np.ndarray, teeth_mask: np.ndarray | None = None, tongue_mask: np.ndarray | None = None,
                w_teeth: float = 1.0, w_tongue: float = 0.3, tongue_share: float = 0.6, lam: float = 1e-2, log=print):
    """A map from SMPL-X's jaw rotation (axis-angle, 3) to GNM's lower-face expression coefficients. For sampled jaw rotations:
    SMPL-X's face is posed by its own skinning (the jaw joint only), and GNM's lower teeth and gums are turned rigidly about SMPL-X's
    jaw joint by the same rotation (the tongue by `tongue_share` of it, its root being on the jaw); GNM's lower-face coefficients are
    fitted (ridge, closed form) to move GNM's exterior skin to SMPL-X's corresponding points and the lower teeth / gums (weight
    w_teeth, per vertex, scaled to the skin's count) and the tongue (w_tongue) to their turned positions. So lips and lower teeth open
    together. Then a polynomial in the rotation (JAW_FEATURES) is fitted to the coefficients. Returns (M (K, len(lower_idx)), report)."""
    rng = np.random.default_rng(0)
    th = np.concatenate([
        np.stack([np.linspace(-0.05, 0.6, 27), np.zeros(27), np.zeros(27)], 1),                       # open / close
        np.stack([rng.uniform(-0.05, 0.5, 60), rng.uniform(-0.15, 0.15, 60), rng.uniform(-0.08, 0.08, 60)], 1)])
    pose0 = np.zeros((55, 3))
    v0 = smplx_lbs(m, np.zeros(0), pose0)
    J22 = (m.J_regressor @ m.v_template)[sources.JAW]
    L = len(lower_idx)
    Bsk = exp_basis_head_b[lower_idx][:, ext_mask_head].reshape(L, -1).T.astype(np.float64)              # (3 Vs, L)
    blocks, weights = [Bsk], [np.ones(Bsk.shape[0])]
    n_skin = int(ext_mask_head.sum())
    if teeth_mask is not None and teeth_mask.any():
        Bt = exp_basis_head_b[lower_idx][:, teeth_mask].reshape(L, -1).T.astype(np.float64)
        blocks.append(Bt)
        weights.append(np.full(Bt.shape[0], w_teeth * np.sqrt(n_skin / teeth_mask.sum())))
    if tongue_mask is not None and tongue_mask.any():
        Bn = exp_basis_head_b[lower_idx][:, tongue_mask].reshape(L, -1).T.astype(np.float64)
        blocks.append(Bn)
        weights.append(np.full(Bn.shape[0], w_tongue * np.sqrt(n_skin / tongue_mask.sum())))
    B = np.concatenate(blocks, 0)
    wv = np.concatenate(weights)
    Bw = B * wv[:, None]
    A = Bw.T @ Bw + lam * np.eye(L)
    F, bary = corr['faces'][ext_mask_head], corr['bary'][ext_mask_head]
    C, errs, terr = [], [], []
    for t in th:
        p = pose0.copy()
        p[sources.JAW] = t
        vt = smplx_lbs(m, np.zeros(0), p)
        d_skin = np.einsum('pk,pkd->pd', bary, vt[F]) - np.einsum('pk,pkd->pd', bary, v0[F])
        targets = [d_skin.reshape(-1)]
        Rj = sources.rodrigues(t[None])[0]
        if teeth_mask is not None and teeth_mask.any():
            q = gv_head[teeth_mask] - J22
            targets.append((q @ Rj.T - q).reshape(-1))
        if tongue_mask is not None and tongue_mask.any():
            Rh = sources.rodrigues(tongue_share * t[None])[0]
            q = gv_head[tongue_mask] - J22
            targets.append((q @ Rh.T - q).reshape(-1))
        y = np.concatenate(targets)
        c = np.linalg.solve(A, Bw.T @ (y * wv))
        C.append(c)
        res = (B @ c - y).reshape(-1, 3)
        moved = np.linalg.norm(d_skin, axis=1) > 1e-4
        if moved.any():
            errs.append(float(np.linalg.norm(res[:n_skin][moved], axis=1).mean()))
        if teeth_mask is not None and teeth_mask.any():
            nt = int(teeth_mask.sum())
            terr.append(float(np.linalg.norm(res[n_skin:n_skin + nt], axis=1).mean()))
    C = np.array(C)
    X = jaw_features(th)
    M = np.linalg.lstsq(X, C, rcond=None)[0]
    fit_err = float(np.abs(X @ M - C).mean())
    rep = dict(samples=int(len(th)), skin_residual_mm_mean=round(1000 * float(np.mean(errs)), 2) if errs else None,
               skin_residual_mm_max=round(1000 * float(np.max(errs)), 2) if errs else None,
               lower_teeth_residual_mm_mean=round(1000 * float(np.mean(terr)), 2) if terr else None,
               coefficient_fit_mean_abs=round(fit_err, 4), coefficient_range=[round(float(C.min()), 2), round(float(C.max()), 2)],
               weights=dict(teeth=w_teeth, tongue=w_tongue, tongue_share=tongue_share, ridge=lam))
    log('jaw map:', rep)
    return M, rep
