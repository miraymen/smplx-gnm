"""Put GNM's head onto SMPL-X's template head.

1. Umeyama similarity from the 68 iBUG landmarks of both models.
2. A dense fit, refining the similarity and GNM's head identity (the 170 head components; eyes and teeth stay at GNM's mean),
   regularised towards zero: a robust point-to-plane distance between GNM's exterior skin and SMPL-X's head above the seam, both
   ways, plus the landmarks.
3. The fit error per FLAME region (mm): SMPL-X's head vertices to GNM's fitted skin surface.
"""
from __future__ import annotations

import numpy as np
import torch

from . import mesh_utils as mu


def _rot(aa: torch.Tensor) -> torch.Tensor:
    th = aa.norm().clamp_min(1e-12)
    k = aa / th
    K = torch.zeros(3, 3, dtype=aa.dtype, device=aa.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=aa.dtype, device=aa.device) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def fit(g, gnm_lmk_init, smplx_lmk, smplx_v, smplx_f, target_v_mask, target_f_mask, gnm_ext_mask, ring, head_comps,
        steps: int = 600, lam_id: float = 1e-3, w_lmk: float = 0.2, sigma: float = 0.005, device: str = 'cuda', log=print,
        scale: str = 'fixed1'):
    """Returns dict(s, R, t, identity (I,), history). GNM positions map to SMPL-X's frame as x' = s R x + t."""
    dev = torch.device(device if torch.cuda.is_available() else 'cpu')
    dt = torch.float64
    s0, R0, t0 = mu.umeyama(gnm_lmk_init, smplx_lmk)
    if scale == 'fixed1':                    # both models are metric: a rigid alignment, GNM's identity explains the size
        s0 = 1.0
        t0 = smplx_lmk.mean(0) - R0 @ gnm_lmk_init.mean(0)
    log(f'umeyama: scale {s0:.4f}, landmark rms {np.sqrt(((s0 * gnm_lmk_init @ R0.T + t0 - smplx_lmk) ** 2).sum(1).mean()) * 1000:.2f} mm')
    T = torch.tensor(g.template, dtype=dt, device=dev)
    ext = torch.tensor(np.where(gnm_ext_mask)[0], device=dev)
    Bh = torch.tensor(g.identity_basis[head_comps][:, gnm_ext_mask], dtype=dt, device=dev)      # (H, Ve, 3)
    Bh_all = torch.tensor(g.identity_basis[head_comps], dtype=dt, device=dev)                  # (H, V, 3) (landmarks)
    lidx = torch.tensor(g.landmark_idx, device=dev)
    lw = torch.tensor(g.landmark_w, dtype=dt, device=dev)
    tgt_v = torch.tensor(smplx_v[target_v_mask], dtype=dt, device=dev)
    tgt_n = torch.tensor(mu.vertex_normals(smplx_v, smplx_f)[target_v_mask], dtype=dt, device=dev)
    L = torch.tensor(smplx_lmk, dtype=dt, device=dev)
    r = torch.zeros(3, dtype=dt, device=dev, requires_grad=True)
    ls = torch.zeros(1, dtype=dt, device=dev, requires_grad=True)
    tt = torch.zeros(3, dtype=dt, device=dev, requires_grad=True)
    psi = torch.zeros(len(head_comps), dtype=dt, device=dev, requires_grad=True)
    R0t, t0t = torch.tensor(R0, dtype=dt, device=dev), torch.tensor(t0, dtype=dt, device=dev)
    groups = [{'params': [r, tt], 'lr': 2e-3}, {'params': [psi], 'lr': 3e-2}]
    if scale == 'free':
        groups.append({'params': [ls], 'lr': 2e-3})
    opt = torch.optim.Adam(groups)
    rc = torch.tensor(ring.axis_c, dtype=dt, device=dev)
    rn = torch.tensor(ring.axis_n, dtype=dt, device=dev)
    seam_h = float(np.min((smplx_v[ring.loop] - ring.axis_c) @ ring.axis_n))
    gm = lambda d: (d ** 2) / (d ** 2 + sigma ** 2)                                            # Geman-McClure
    hist = []
    for it in range(steps):
        R = _rot(r) @ R0t
        s = s0 * torch.exp(ls)
        t = t0t + tt
        ve = T[ext] + torch.einsum('h,hvd->vd', psi, Bh)
        pe = s * ve @ R.T + t
        above = ((pe - rc) @ rn) > seam_h - 0.005                                              # GNM's skin above the seam (- 5 mm)
        pa = pe[above]
        d = torch.cdist(pa, tgt_v)
        nn = d.argmin(1)
        e1 = ((pa - tgt_v[nn]) * tgt_n[nn]).sum(1)                                            # point-to-plane, GNM -> SMPL-X
        d2 = torch.cdist(tgt_v, pa)
        nn2 = d2.argmin(1)
        e2 = (tgt_v - pa[nn2]).norm(dim=1)                                                      # point-to-point, SMPL-X -> GNM
        vl = T + torch.einsum('h,hvd->vd', psi, Bh_all)
        gl = (lw[..., None] * vl[lidx]).sum(1)
        el = ((s * gl @ R.T + t - L) ** 2).sum(1)
        loss = gm(e1).mean() + gm(e2).mean() + w_lmk * (el / (0.01 ** 2)).clamp(max=10).mean() * 0.01 + lam_id * (psi ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0 or it == steps - 1:
            rec = dict(it=it, loss=float(loss.detach()), p2plane_mm=float(e1.abs().median() * 1000), p2p_mm=float(e2.median() * 1000),
                       lmk_rms_mm=float(el.mean().sqrt() * 1000), psi_norm=float(psi.norm()), scale=float(s))
            hist.append(rec)
            log(f"  it {it:4d} loss {rec['loss']:.4f} gnm->smplx {rec['p2plane_mm']:.2f} mm  smplx->gnm {rec['p2p_mm']:.2f} mm  "
                f"landmarks {rec['lmk_rms_mm']:.2f} mm  |psi| {rec['psi_norm']:.2f}  scale {rec['scale']:.4f}")
    R = (_rot(r) @ R0t).detach().cpu().numpy()
    identity = np.zeros(g.identity_basis.shape[0])
    identity[head_comps] = psi.detach().cpu().numpy()
    return dict(s=float(s0 * np.exp(float(ls))), R=R, t=(t0t + tt).detach().cpu().numpy(), identity=identity, history=hist)


def region_errors(smplx_v, verts_by_region: dict, gnm_v_aligned, gnm_skin_f) -> dict:
    """Distance (mm) from SMPL-X's head vertices of each region to GNM's fitted skin surface: mean, median, 95th percentile, max."""
    out = {}
    for name, idx in verts_by_region.items():
        if len(idx) == 0:
            continue
        _, d, _, _ = mu.closest_points(smplx_v[idx], gnm_v_aligned, gnm_skin_f)
        d = d * 1000
        out[name] = dict(n=int(len(idx)), mean=round(float(d.mean()), 2), median=round(float(np.median(d)), 2),
                         p95=round(float(np.percentile(d, 95)), 2), max=round(float(d.max()), 2))
    return out


LANDMARK_GROUPS = {'jaw contour (0-16)': range(0, 17), 'brows (17-26)': range(17, 27), 'nose (27-35)': range(27, 36),
                   'eyes (36-47)': range(36, 48), 'mouth (48-67)': range(48, 68)}


def landmark_errors(gnm_lmk_aligned: np.ndarray, smplx_lmk: np.ndarray) -> dict:
    """RMS distance (mm) between the two models' 68 landmarks after the alignment, per iBUG group."""
    d = np.linalg.norm(gnm_lmk_aligned - smplx_lmk, axis=1) * 1000
    return {k: round(float(np.sqrt((d[list(ix)] ** 2).mean())), 2) for k, ix in LANDMARK_GROUPS.items()}
