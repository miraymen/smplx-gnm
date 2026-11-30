"""Loaders for the two source models and their reference forward passes (NumPy).

SMPL-X v1.1 (``SMPLX_{NEUTRAL,FEMALE,MALE}.npz``, from https://smpl-x.is.tue.mpg.de) and GNM V3 head (``gnm_head.npz``, downloaded by
``gnm.shape.gnm_numpy.GNM.from_remote`` or from https://github.com/google/GNM). Nothing here is redistributed: these functions read the
user's own copies.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

# SMPL-X joint indices used by the merge (smplx package order)
NECK, HEAD, JAW, LEFT_EYE, RIGHT_EYE = 12, 15, 22, 23, 24
NUM_SMPLX_JOINTS = 55
NUM_BETAS_MAX = 300


@dataclasses.dataclass
class SMPLX:
    v_template: np.ndarray          # (V, 3)
    faces: np.ndarray               # (F, 3)
    shapedirs: np.ndarray           # (V, 3, 300): body shape only (the 100 expression components are dropped by the merge)
    exprdirs: np.ndarray            # (V, 3, 100)
    posedirs: np.ndarray            # (V, 3, 486)
    J_regressor: np.ndarray         # (55, V)
    weights: np.ndarray             # (V, 55)
    parents: np.ndarray             # (55,)
    lmk_faces_idx: np.ndarray       # (51,)
    lmk_bary: np.ndarray            # (51, 3)
    dyn_lmk_faces_idx: np.ndarray   # (79, 17)
    dyn_lmk_bary: np.ndarray        # (79, 17, 3)
    hands_components_l: np.ndarray  # (45, 45)
    hands_components_r: np.ndarray
    hands_mean_l: np.ndarray        # (45,)
    hands_mean_r: np.ndarray
    vt: np.ndarray                  # (VT, 2)
    ft: np.ndarray                  # (F, 3)
    gender: str


def load_smplx(path: str | Path) -> SMPLX:
    z = np.load(path, allow_pickle=True)
    sd = np.asarray(z['shapedirs'], np.float64)
    if sd.shape[-1] < NUM_BETAS_MAX + 100:
        raise ValueError(f'{path}: expected SMPL-X v1.1 shapedirs with 400 components (300 shape + 100 expression), got {sd.shape}')
    name = Path(path).stem.lower()
    gender = 'female' if 'female' in name else 'male' if 'male' in name else 'neutral'
    return SMPLX(
        v_template=np.asarray(z['v_template'], np.float64), faces=np.asarray(z['f'], np.int64),
        shapedirs=sd[..., :NUM_BETAS_MAX], exprdirs=sd[..., NUM_BETAS_MAX:NUM_BETAS_MAX + 100],
        posedirs=np.asarray(z['posedirs'], np.float64), J_regressor=np.asarray(z['J_regressor'], np.float64),
        weights=np.asarray(z['weights'], np.float64), parents=np.asarray(z['kintree_table'][0], np.int64),
        lmk_faces_idx=np.asarray(z['lmk_faces_idx'], np.int64), lmk_bary=np.asarray(z['lmk_bary_coords'], np.float64),
        dyn_lmk_faces_idx=np.asarray(z['dynamic_lmk_faces_idx'], np.int64),
        dyn_lmk_bary=np.asarray(z['dynamic_lmk_bary_coords'], np.float64),
        hands_components_l=np.asarray(z['hands_componentsl'], np.float64), hands_components_r=np.asarray(z['hands_componentsr'], np.float64),
        hands_mean_l=np.asarray(z['hands_meanl'], np.float64), hands_mean_r=np.asarray(z['hands_meanr'], np.float64),
        vt=np.asarray(z['vt'], np.float64), ft=np.asarray(z['ft'], np.int64), gender=gender)


def smplx_landmarks68(m: SMPLX, verts: np.ndarray) -> np.ndarray:
    """The 68 iBUG landmarks of SMPL-X for a frontal head: the 17 contour points of the dynamic set's frontal entry (index 0, as the
    smplx package picks it for a zero neck rotation), then the 51 static points."""
    def bary(fidx, w):
        tri = verts[m.faces[fidx]]
        return np.einsum('...k,...kd->...d', w, tri)
    contour = bary(m.dyn_lmk_faces_idx[0], m.dyn_lmk_bary[0])
    static = bary(m.lmk_faces_idx, m.lmk_bary)
    return np.concatenate([contour, static], 0)


@dataclasses.dataclass
class GNM:
    template: np.ndarray            # (V, 3)
    identity_basis: np.ndarray      # (I, V, 3)
    expression_basis: np.ndarray    # (E, V, 3)
    joints: np.ndarray              # (J, 3)
    joint_identity_basis: np.ndarray  # (I, J, 3)
    parents: np.ndarray             # (J,)
    joint_names: list
    skinning: np.ndarray            # (J, V)
    pose_correctives: np.ndarray    # (9 J, 3 V)
    triangles: np.ndarray           # (T, 3)
    triangle_uvs: np.ndarray        # (T, 3, 2)
    vertex_groups: np.ndarray       # (G, V)
    vertex_group_names: list
    mesh_component_names: list
    identity_names: list
    expression_names: list
    mirror_indices: np.ndarray
    landmark_idx: np.ndarray        # (68, 3)
    landmark_w: np.ndarray          # (68, 3)
    version: str

    def group(self, name: str) -> np.ndarray:
        return self.vertex_groups[self.vertex_group_names.index(name)] > 0.5

    def bind(self, identity=None, expression=None) -> tuple[np.ndarray, np.ndarray]:
        v = self.template.copy()
        j = self.joints.copy()
        if identity is not None:
            v = v + np.einsum('i,ivd->vd', identity, self.identity_basis)
            j = j + np.einsum('i,ijd->jd', identity, self.joint_identity_basis)
        if expression is not None:
            v = v + np.einsum('e,evd->vd', expression, self.expression_basis)
        return v, j

    def landmarks(self, verts: np.ndarray) -> np.ndarray:
        return np.einsum('lk,lkd->ld', self.landmark_w, verts[self.landmark_idx])


def load_gnm(npz: str | Path, landmarks_txt: str | Path) -> GNM:
    z = np.load(npz, allow_pickle=True)
    lm = np.loadtxt(landmarks_txt)
    s = lambda k: [str(x) for x in z[k]]
    return GNM(
        template=np.asarray(z['template_vertex_positions'], np.float64),
        identity_basis=np.asarray(z['vertex_identity_basis'], np.float32),
        expression_basis=np.asarray(z['expression_basis'], np.float32),
        joints=np.asarray(z['template_joint_positions'], np.float64),
        joint_identity_basis=np.asarray(z['joint_identity_basis'], np.float64),
        parents=np.asarray(z['joint_parent_indices'], np.int64), joint_names=s('joint_names'),
        skinning=np.asarray(z['skinning_weights'], np.float64),
        pose_correctives=np.asarray(z['pose_correctives_regressor'], np.float32),
        triangles=np.asarray(z['triangles'], np.int64), triangle_uvs=np.asarray(z['triangle_uvs'], np.float32),
        vertex_groups=np.asarray(z['vertex_groups'], np.float32), vertex_group_names=s('vertex_group_names'),
        mesh_component_names=s('mesh_component_names'), identity_names=s('identity_names'), expression_names=s('expression_names'),
        mirror_indices=np.asarray(z['mirror_indices'], np.int64),
        landmark_idx=lm[:, ::2].astype(np.int64), landmark_w=lm[:, 1::2].astype(np.float64),
        version=str(z['version']) if 'version' in z.files else '?')


def rodrigues(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (..., 3) to rotation matrices (..., 3, 3)."""
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    th = th[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def lbs_np(v: np.ndarray, joints: np.ndarray, parents: np.ndarray, rots: np.ndarray, weights: np.ndarray,
           transl: np.ndarray | None = None) -> np.ndarray:
    """Linear blend skinning: v (V, 3) bind-pose vertices, joints (J, 3), parents (J,) (root -1 or itself), rots (J, 3, 3),
    weights (V, J). The root's local translation is its joint position (+ transl)."""
    J = len(joints)
    G = np.zeros((J, 4, 4))
    for j in range(J):
        p = parents[j]
        local = np.eye(4)
        local[:3, :3] = rots[j]
        local[:3, 3] = joints[j] - (joints[p] if 0 <= p < j else 0)
        if not (0 <= p < j) and transl is not None:
            local[:3, 3] = local[:3, 3] + transl
        G[j] = (G[p] @ local) if 0 <= p < j else local
    A = G.copy()
    A[:, :3, 3] -= np.einsum('jab,jb->ja', G[:, :3, :3], joints)
    T = np.einsum('vj,jab->vab', weights, A)
    return np.einsum('vab,vb->va', T[:, :3, :3], v) + T[:, :3, 3]


def gnm_forward_np(g: GNM, identity, expression, rotations, translation) -> np.ndarray:
    """GNM's own forward pass, as gnm/shape/gnm_common.py computes it: bind pose (identity + expression), pose correctives from
    (R - I) of every joint, then linear blend skinning. Used to check this package's reimplementation against GNM's."""
    v, j = g.bind(identity, expression)
    R = rodrigues(np.asarray(rotations, np.float64))
    feat = (R - np.eye(3)).reshape(-1)
    v = v + (feat @ g.pose_correctives.astype(np.float64)).reshape(-1, 3)
    return lbs_np(v, j, g.parents, R, g.skinning.T, np.asarray(translation, np.float64))
