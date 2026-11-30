"""Build the SMPLX-GNM model from your own SMPL-X and GNM downloads.

With the source files in the standard layout (see the README):

    data/smplx/SMPLX_NEUTRAL.npz  SMPLX_FEMALE.npz  SMPLX_MALE.npz  SMPL-X__FLAME_vertex_ids.npy
    data/flame/FLAME_masks.pkl
    data/gnm/gnm_head.npz  head_sparse_68.txt

    python -m smplx_gnm.build.build_model --data data --gender all        # -> models/{neutral,female,male}/smplx_gnm.npz

or with every file given explicitly:

    python -m smplx_gnm.build.build_model \
        --smplx PATH/SMPLX_NEUTRAL.npz \
        --flame-ids PATH/SMPL-X__FLAME_vertex_ids.npy --flame-masks PATH/FLAME_masks.pkl \
        --gnm-npz PATH/gnm_head.npz --gnm-landmarks PATH/gnm/shape/data/landmarks/head_sparse_68.txt \
        --out models/neutral

Writes OUT/smplx_gnm.npz (the merged model, for your own use under the SMPL-X licence: do not redistribute it) and OUT/report.json
(the seam, the alignment's error per region, the weld checks).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import align, assemble as asm, mesh_utils as mu, seam, sources


def log_to(path):
    f = open(path, 'a')

    def log(*a):
        msg = ' '.join(str(x) for x in a)
        print(msg, flush=True)
        f.write(time.strftime('%H:%M:%S ') + msg + '\n')
        f.flush()
    return log


GENDERS = ('neutral', 'female', 'male')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='a folder with the standard layout (smplx/, flame/, gnm/): fills in the five source paths below')
    ap.add_argument('--gender', choices=GENDERS + ('all',), default='neutral', help='with --data: which SMPL-X model to build on')
    ap.add_argument('--smplx', help='SMPLX_NEUTRAL.npz / SMPLX_FEMALE.npz / SMPLX_MALE.npz (SMPL-X v1.1)')
    ap.add_argument('--flame-ids', help='SMPL-X__FLAME_vertex_ids.npy (SMPL-X download)')
    ap.add_argument('--flame-masks', help='FLAME_masks.pkl (FLAME download)')
    ap.add_argument('--gnm-npz', help="gnm_head.npz (GNM Head V3)")
    ap.add_argument('--gnm-landmarks', help="head_sparse_68.txt (GNM's repository, gnm/shape/data/landmarks/)")
    ap.add_argument('--out', help='the output folder (default with --data: models/GENDER)')
    ap.add_argument('--below-chin', type=float, default=0.035, help='the seam ring: at least this far under the chin at the front (m)')
    ap.add_argument('--ring-k', type=int, default=None, help='force the seam ring (graph distance from the FLAME border)')
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--lam-id', type=float, default=1e-3)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--scale', choices=['fixed1', 'free', 'umeyama'], default='fixed1',
                    help='the alignment\'s scale: 1 (both models are metric), free, or fixed at the landmarks\' Umeyama scale')
    ap.add_argument('--stop-after', choices=['align', 'all'], default='all')
    ap.add_argument('--jaw-components', type=int, default=150, help='the jaw map uses the first K of GNM\'s 150 lower-face components')
    ap.add_argument('--jaw-teeth-weight', type=float, default=0.0, help='the jaw map: weight of the lower teeth turning with the jaw')
    ap.add_argument('--jaw-tongue-weight', type=float, default=0.3, help='the jaw map: weight of the tongue (turning with 0.6 of the jaw)')
    ap.add_argument('--band-front', type=float, default=0.030, help='the blend band above the seam at the front, under the chin (m)')
    ap.add_argument('--band-back', type=float, default=0.050, help='the blend band at the back of the neck (m); in between by azimuth')
    ap.add_argument('--band-hold', type=float, default=0.003, help='just above the seam GNM\'s skin lies on SMPL-X\'s for this height (m)')
    a = ap.parse_args()
    for ag in resolve_inputs(ap, a):
        build(ag)


SOURCES = (('smplx', 'smplx/SMPLX_{G}.npz'), ('flame_ids', 'smplx/SMPL-X__FLAME_vertex_ids.npy'), ('flame_masks', 'flame/FLAME_masks.pkl'),
           ('gnm_npz', 'gnm/gnm_head.npz'), ('gnm_landmarks', 'gnm/head_sparse_68.txt'))


def resolve_inputs(ap, a):
    """The build's inputs: explicit paths, or the standard layout under --data (one build per gender with --gender all)."""
    genders = GENDERS if a.gender == 'all' else (a.gender,)
    if a.gender == 'all' and (a.smplx or a.out):
        ap.error('--gender all builds every gender from --data: leave out --smplx and --out')
    runs = []
    for gender in genders:
        b = argparse.Namespace(**vars(a))
        b.gender = gender
        if a.data:
            for key, rel in SOURCES:
                if not getattr(b, key):
                    setattr(b, key, str(Path(a.data) / rel.format(G=gender.upper())))
            b.out = b.out or str(Path('models') / gender)
        missing = [k for k, _ in SOURCES if not getattr(b, k)] + ([] if b.out else ['out'])
        if missing:
            ap.error('missing ' + ', '.join('--' + k.replace('_', '-') for k in missing) + ' (or give --data with the standard layout)')
        absent = [getattr(b, k) for k, _ in SOURCES if not Path(getattr(b, k)).exists()]
        if absent:
            ap.error('not found: ' + ', '.join(absent) + ' (see the README for where each file comes from)')
        runs.append(b)
    return runs


def build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / 'build.log')
    rep = dict(inputs=dict(smplx=Path(a.smplx).name, gnm=Path(a.gnm_npz).name))

    m = sources.load_smplx(a.smplx)
    g = sources.load_gnm(a.gnm_npz, a.gnm_landmarks)
    flame_ids = np.load(a.flame_ids).astype(np.int64)
    with open(a.flame_masks, 'rb') as fh:
        masks = pickle.load(fh, encoding='latin1')
    log(f'SMPL-X {m.gender}: {len(m.v_template)} vertices; GNM {g.version}: {len(g.template)} vertices, identity '
        f'{g.identity_basis.shape[0]}, expression {g.expression_basis.shape[0]}, joints {g.joint_names}')

    # ---- 1. the seam ring on SMPL-X's neck
    lmk = sources.smplx_landmarks68(m, m.v_template)
    eyeballs = np.concatenate([flame_ids[masks[k]] for k in ('left_eyeball', 'right_eyeball') if k in masks])
    ring = seam.choose_ring(m.v_template, m.faces, flame_ids, chin=lmk[8], below_chin=a.below_chin, ring_k=a.ring_k)
    rep['seam'] = dict(ring_k=ring.k, ring_vertices=int(len(ring.loop)), front_y=round(ring.front_y, 4), back_y=round(ring.back_y, 4),
                       chin_y=round(ring.chin_y, 4), front_below_chin_mm=round((ring.chin_y - ring.front_y) * 1000, 1),
                       smplx_vertices_kept=int(ring.keep_v.sum()), smplx_vertices_dropped=int((~ring.keep_v).sum()),
                       axis_normal=[round(x, 4) for x in ring.axis_n.tolist()])
    log('seam ring:', json.dumps(rep['seam']))

    # ---- 2. alignment
    is_head = np.zeros(len(m.v_template), bool)
    is_head[flame_ids] = True
    target = is_head & ~ring.keep_v
    target[ring.loop] = True
    target[eyeballs] = False
    head_comps = np.array([i for i, n in enumerate(g.identity_names) if n.startswith('head')])
    ext = g.group('skin_exterior')
    fitres = align.fit(g, g.landmarks(g.template), lmk, m.v_template, m.faces, target, None, ext, ring, head_comps,
                       steps=a.steps, lam_id=a.lam_id, device=a.device, log=log, scale=a.scale)
    s, R, t, ide = fitres['s'], fitres['R'], fitres['t'], fitres['identity']
    gv, gj = g.bind(ide, None)
    gv_al, gj_al = s * gv @ R.T + t, s * gj @ R.T + t
    skin_f = g.group('skin')[g.triangles].all(1)
    regions = {}
    for name, idx in masks.items():
        if name in ('left_eyeball', 'right_eyeball', 'boundary'):
            continue
        vid = flame_ids[np.asarray(idx, np.int64)]
        regions[name] = vid[target[vid]]
    regions['all above the seam'] = np.where(target)[0]
    rep['alignment'] = dict(scale_mode=a.scale, scale=round(s, 5), identity_norm=round(float(np.linalg.norm(ide)), 3),
                            landmarks_rms_mm=align.landmark_errors(g.landmarks(gv_al), lmk),
                            history=fitres['history'], error_mm=align.region_errors(m.v_template, regions, gv_al, g.triangles[skin_f]))
    J = m.J_regressor @ m.v_template
    rep['joints_after_alignment_mm'] = {
        'GNM neck vs SMPL-X neck (12)': np.round((gj_al[0] - J[sources.NECK]) * 1000, 1).tolist(),
        'GNM head vs SMPL-X head (15)': np.round((gj_al[1] - J[sources.HEAD]) * 1000, 1).tolist(),
        'GNM left eye vs SMPL-X left eye (23)': np.round((gj_al[2] - J[sources.LEFT_EYE]) * 1000, 1).tolist(),
        'GNM right eye vs SMPL-X right eye (24)': np.round((gj_al[3] - J[sources.RIGHT_EYE]) * 1000, 1).tolist()}
    rep['joints_after_alignment_mm'] = {k: dict(xyz=v, norm=round(float(np.linalg.norm(v)), 1))
                                        for k, v in rep['joints_after_alignment_mm'].items()}
    log('alignment error per region (mm):', json.dumps(rep['alignment']['error_mm']))
    log('landmarks after alignment, rms per group (mm):', json.dumps(rep['alignment']['landmarks_rms_mm']))
    log('joints after alignment (mm):', json.dumps(rep['joints_after_alignment_mm']))
    np.savez(out / 'align.npz', s=s, R=R, t=t, identity=ide, ring_loop=ring.loop, ring_k=ring.k, keep_v=ring.keep_v,
             axis_c=ring.axis_c, axis_n=ring.axis_n)
    (out / 'report.json').write_text(json.dumps(rep, indent=1))
    if a.stop_after == 'align':
        log('ALIGN_DONE')
        return

    # ---- 3. cut GNM along the ring and stitch its border onto the ring (no strip: one shared boundary)
    ring_xyz = m.v_template[ring.loop]
    keep_g, keep_gf, border, openings = asm.cut_head(gv_al, g, ring, ring_xyz, margin=0.0, log=log)
    W = asm.stitch(m, ring, gv_al, g, keep_g, keep_gf, border, log=log)
    keep_g, keep_gf = W['keep_g'], W['keep_gf']                   # without the border's clipped corner faces
    hid, nb = W['head_ids'], W['nb']
    skin = g.group('skin')
    ext = g.group('skin_exterior')
    skin_face = np.concatenate([np.ones(W['n_body_f'], bool), skin[g.triangles[keep_gf]].all(1)])
    loops = mu.boundary_loops(W['faces'][skin_face])
    rep['weld'] = dict(body_vertices=int(nb), head_vertices=int(len(hid)), faces=int(len(W['faces'])), fan_faces=int(W['n_fans']),
                       border_merged_into_ring=int(len(W['merged'])), border_on_ring_edges=int(len(W['seam_v'])),
                       border_to_ring_before_mm=W['border_to_ring_mm'],
                       gnm_skin_openings=[int(len(l)) for l in openings], merged_skin_borders=sorted(int(len(l)) for l in loops),
                       ring_or_border_still_open=bool(any(set(l.tolist()) & (set(W['ring'].tolist()) | set(W['border'].tolist())) for l in loops)))
    # every half-edge used at most once, and no edge in more than two faces
    he = mu.edges_of(W['faces'][skin_face])
    rep['weld']['duplicate_half_edges'] = int(len(he) - len(set(map(tuple, he))))
    log('weld:', json.dumps(rep['weld']))

    # ---- 4. the blend band, and SMPL-X's attributes on GNM's vertices
    # alpha: SMPL-X's share, 1 at the seam -> 0 at the band's top (a smootherstep in the height above the ring, so the join has matching
    # tangents at both ends); the band is shallow at the front (the chin is close) and deep at the back
    gvh = gv_al[hid].copy()
    sl = W['seam_v'] - nb
    gvh[sl] = W['V'][W['seam_v']]
    hb = asm.heights_above_ring(gvh, ring, ring_xyz)
    exterior = ext[hid]
    az, _ = seam.azimuth_height(gvh, ring)
    raz, _ = seam.azimuth_height(ring_xyz, ring)
    az_front = raz[np.argmax(ring_xyz[:, 2])]
    band_h = a.band_front + (a.band_back - a.band_front) * (1 - np.cos(az - az_front)) / 2
    a_ = np.where(exterior, 1.0 - asm.smootherstep((hb - a.band_hold) / (band_h - a.band_hold)), 0.0)
    a_[sl] = 1.0
    b_ = np.ones(len(hid))                           # GNM's bases at full strength: the band's blend takes them to zero at the seam
    head_face_mask = is_head[m.faces].all(1) & ~np.isin(m.faces, eyeballs).any(1)
    corr = asm.transfer_from_smplx(gvh, m, head_face_mask)
    # the band follows SMPL-X's own posed surface: each band vertex keeps the SMPL-X triangle and barycentric point it lies on, and
    # the model blends it from GNM's posed position (1 - alpha) to that point of SMPL-X's posed triangle (alpha); the SMPL-X head
    # vertices these triangles use are computed alongside (hidden: in no face, not in the output)
    band_v = np.where(exterior & (a_ > 0))[0]
    band_v = band_v[~np.isin(band_v, sl)]
    att = corr['faces'][band_v]
    ghost = np.setdiff1d(np.unique(att), W['body_ids'])
    all_map = W['b_map'].copy()
    all_map[ghost] = nb + len(hid) + np.arange(len(ghost))
    band_attach = all_map[att]
    assert (band_attach >= 0).all()
    band_bary = corr['bary'][band_v]
    bend = np.zeros(len(hid), bool)
    bend[band_v] = True
    Wg = asm.gnm_weights_on_smplx(g, hid)
    # the skin takes SMPL-X's weights everywhere (the head turns about SMPL-X's own head joint, so SMPL-X's weights, made for that
    # pivot, are the right ones; GNM's were made for its own pivot, 57 mm lower); GNM's inner parts keep GNM's (eyeballs on the eye
    # joints, teeth / gums / tongue rigid with the head)
    skin_h = skin[hid]
    W_head = np.where(skin_h[:, None], corr['weights'], Wg)
    # SMPL-X's pose correctives on the skin, without its jaw and eye columns (GNM's expressions and eyes do those)
    jaw_eye_cols = np.concatenate([np.arange((j - 1) * 9, j * 9) for j in (sources.JAW, sources.LEFT_EYE, sources.RIGHT_EYE)])
    pd_head = corr['posedirs'] * skin_h[:, None, None]
    pd_head[..., jaw_eye_cols] = 0
    def smplx_rows(ids):
        Wr = m.weights[ids].copy()
        Wr[:, sources.HEAD] += Wr[:, [sources.JAW, sources.LEFT_EYE, sources.RIGHT_EYE]].sum(1)
        Wr[:, [sources.JAW, sources.LEFT_EYE, sources.RIGHT_EYE]] = 0
        pd = m.posedirs[ids].copy()
        pd[..., jaw_eye_cols] = 0
        return Wr, pd
    W_body, pd_body = smplx_rows(W['body_ids'])
    W_ghost, pd_ghost = smplx_rows(ghost)
    rep['band'] = dict(front_m=a.band_front, back_m=a.band_back, hold_m=a.band_hold, vertices_in_band=int(((a_ > 0) & (a_ < 1)).sum()),
                       attached_to_smplx=int(len(band_v)), hidden_smplx_vertices=int(len(ghost)),
                       moved_onto_smplx_mm=dict(median=round(float(np.median(corr['dist'][bend]) * 1000), 2) if bend.any() else 0.0,
                                                max=round(float(corr['dist'][bend].max() * 1000), 2) if bend.any() else 0.0),
                       transfer_distance_mm_in_band=dict(
                           median=round(float(np.median(corr['dist'][a_ > 0]) * 1000), 2),
                           max=round(float(corr['dist'][a_ > 0].max() * 1000), 2)))
    log('band:', json.dumps(rep['band']))

    # ---- 5. GNM's bases in SMPL-X's frame (the alignment's rotation and scale)
    rot = lambda X: (s * np.asarray(X, np.float32) @ R.T.astype(np.float32)).astype(np.float32)
    id_b = rot(g.identity_basis[:, hid]) * b_[None, :, None].astype(np.float32)
    ex_b = rot(g.expression_basis[:, hid]) * b_[None, :, None].astype(np.float32)
    # GNM's pose correctives of its eye joints only (the eyelids following the gaze); its neck / head correctives belong to its own
    # skinning, which the skin no longer uses
    pc = rot(g.pose_correctives.reshape(len(g.joints) * 9, -1, 3)[:, hid])
    pc[:18] = 0
    eye_t = gj_al[2:4]
    eye_id = rot(g.joint_identity_basis[:, 2:4])

    # ---- 6. the jaw map
    prefixes = [n.rsplit('_', 1)[0] for n in g.expression_names]
    lower = np.array([i for i, p_ in enumerate(prefixes) if p_.startswith('lower')])
    lower_all = lower
    lower = lower[:a.jaw_components]
    fit_sel = exterior & (a_ < 0.05) & (corr['dist'] < 0.004)
    lower_teeth = g.group('lower_teeth_and_gums')[hid]
    tongue_h = g.group('tongue')[hid]
    jaw_M, rep['jaw_map'] = asm.fit_jaw_map(m, g, gvh, hid, rot(g.expression_basis[:, hid]), corr, lower, fit_sel,
                                            teeth_mask=lower_teeth, tongue_mask=tongue_h, w_teeth=a.jaw_teeth_weight,
                                            w_tongue=a.jaw_tongue_weight, log=log)
    rep['jaw_map']['lower_face_components'] = [int(lower[0]), int(lower[-1])]
    rep['jaw_map']['components_used'] = int(len(lower))
    rep['expression_groups'] = {p_: [int(i) for i in np.where(np.array(prefixes) == p_)[0][[0, -1]]] for p_ in dict.fromkeys(prefixes)}

    # ---- 7. UVs, parts, landmarks
    all_body_fids = np.where(ring.keep_f)[0]
    body_fids = all_body_fids[W['keep_bf']]
    head_fids = np.where(keep_gf)[0]
    uv_body = m.vt[m.ft[body_fids]]
    uv_head = g.triangle_uvs[head_fids]
    vt_of = {}
    for fi in all_body_fids:
        for k in range(3):
            vt_of.setdefault(int(m.faces[fi, k]), m.vt[m.ft[fi, k]])
    fans = W['fans']
    uv_fans = np.zeros((len(fans), 3, 2))
    for i, tri in enumerate(fans):
        for k, vi in enumerate(tri):
            uv_fans[i, k] = vt_of[int(W['body_ids'][vi])] if vi < nb else corr['uv'][vi - nb]
    comp_names = g.mesh_component_names
    comp_of = np.zeros(len(g.template), np.int64)
    for ci, cn in enumerate(comp_names):
        comp_of[g.group(cn)] = ci
    face_material = np.concatenate([np.zeros(len(body_fids) + len(fans), np.int64), 1 + comp_of[g.triangles[head_fids, 0]]])
    PARTS = ['skin', 'left_eye', 'right_eye', 'upper_teeth', 'upper_gums', 'lower_teeth', 'lower_gums', 'tongue']
    part = np.zeros(len(hid), np.int64)
    gr = lambda n: g.group(n)[hid]
    part[gr('left_eye')] = 1
    part[gr('right_eye')] = 2
    up, lo_, teeth, gums = gr('upper_teeth_and_gums'), gr('lower_teeth_and_gums'), gr('teeth'), gr('gums')
    part[up & teeth] = 3
    part[up & ~teeth] = 4
    part[lo_ & teeth] = 5
    part[lo_ & ~teeth] = 6
    part[gr('tongue')] = 7
    vertex_part = np.concatenate([np.zeros(nb, np.int64), part])
    EYE_LAYERS = ['none', 'cornea', 'sclera', 'iris', 'pupil']        # the cornea (GNM's eye exteriors) is a transparent shell
    eye_layer = np.zeros(len(hid), np.int64)
    for k, gname in ((1, 'eye_exteriors'), (2, 'scleras'), (3, 'irises'), (4, 'pupils')):
        eye_layer[gr(gname)] = k
    vertex_eye_layer = np.concatenate([np.zeros(nb, np.int64), eye_layer])
    lmk_idx = W['h_map'][g.landmark_idx]
    assert (lmk_idx >= 0).all(), 'a GNM landmark vertex was cut'
    rep['parts'] = {n: int((vertex_part == i).sum()) for i, n in enumerate(PARTS)}

    # ---- 8. save
    f32 = lambda x: np.asarray(x, np.float32)
    np.savez(out / 'smplx_gnm.npz',
             format_version=2, gender=m.gender, gnm_version=g.version,
             faces=W['faces'], n_body=nb, body_smplx_ids=W['body_ids'], head_gnm_ids=hid,
             v_body=f32(m.v_template[W['body_ids']]), shapedirs_body=f32(m.shapedirs[W['body_ids']]),
             posedirs_body=f32(pd_body), weights_body=f32(W_body),
             v_head=f32(gvh), shapedirs_head=np.zeros((len(hid), 3, 1), np.float32),
             posedirs_head=f32(pd_head), weights_head=f32(W_head), head_follow=np.ones(len(hid), np.float32), head_skin=skin_h,
             band_vertices=nb + band_v, band_alpha=f32(a_[band_v]), band_attach=band_attach, band_bary=f32(band_bary),
             v_ghost=f32(m.v_template[ghost]), shapedirs_ghost=f32(m.shapedirs[ghost]), posedirs_ghost=f32(pd_ghost),
             weights_ghost=f32(W_ghost), ghost_smplx_ids=ghost,
             identity_basis_head=id_b, expression_basis_head=ex_b, gnm_pose_correctives_head=pc,
             band_a=f32(a_), band_b=f32(b_),
             J_template=f32(m.J_regressor @ m.v_template), J_shapedirs=f32(np.einsum('jv,vdk->jdk', m.J_regressor, m.shapedirs)),
             parents=m.parents, eye_joints_template=f32(eye_t), eye_joints_identity=eye_id,
             gnm_joint_map=np.array([sources.NECK, sources.HEAD, sources.LEFT_EYE, sources.RIGHT_EYE]), align_R=f32(R), align_s=s,
             identity_offset=f32(ide), identity_names=np.array(g.identity_names), expression_names=np.array(g.expression_names),
             jaw_map=f32(jaw_M), jaw_lower_idx=lower, jaw_features=np.array(asm.JAW_FEATURES),
             hands_components_l=f32(m.hands_components_l), hands_components_r=f32(m.hands_components_r),
             hands_mean_l=f32(m.hands_mean_l), hands_mean_r=f32(m.hands_mean_r),
             face_uvs=f32(np.concatenate([uv_body, uv_fans, uv_head], 0)), face_material=face_material,
             material_names=np.array(['smplx_body'] + [f'gnm_{c}' for c in comp_names]),
             vertex_part=vertex_part, part_names=np.array(PARTS), vertex_eye_layer=vertex_eye_layer, eye_layer_names=np.array(EYE_LAYERS), landmarks68_idx=lmk_idx, landmarks68_w=f32(g.landmark_w),
             seam_ring=W['ring'], seam_border=W['border'], seam_vertices=W['seam_v'], seam_a=W['seam_a'], seam_b=W['seam_b'],
             seam_t=f32(W['seam_t']), n_body_faces=W['n_body_f'])
    rep['output'] = dict(file='smplx_gnm.npz', mb=round((out / 'smplx_gnm.npz').stat().st_size / 1e6, 1))
    (out / 'report.json').write_text(json.dumps(rep, indent=1))
    log('BUILD_DONE', json.dumps(rep['output']))


if __name__ == '__main__':
    main()
