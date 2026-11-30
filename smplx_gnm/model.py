"""SMPLXGNM: SMPL-X's body and hands with GNM's head, one batched, differentiable PyTorch layer (smplx-package style).

    from smplx_gnm import SMPLXGNM
    model = SMPLXGNM('models/neutral')
    out = model(betas=..., body_pose=..., gnm_identity=..., gnm_expression=..., jaw_pose=...)
    out.vertices  # (B, V, 3)

Every parameter is optional (zeros); the batch size is taken from the first one given. See the README for the full parameter table.
"""
from __future__ import annotations

import dataclasses

import os

import numpy as np
import torch
from torch import nn

from .lbs import batch_rodrigues, rigid_transforms, skin

HEAD, LEFT_EYE, RIGHT_EYE = 15, 23, 24


@dataclasses.dataclass
class SMPLXGNMOutput:
    vertices: torch.Tensor          # (B, V, 3)
    joints: torch.Tensor            # (B, 55, 3): SMPL-X's joints, posed (the eye joints at GNM's eyeball centres)
    landmarks: torch.Tensor         # (B, 68, 3): GNM's 68 iBUG landmarks on the merged head
    gnm_expression: torch.Tensor    # (B, 383): the expression actually applied (input + the jaw map's lower-face coefficients)
    full_pose: torch.Tensor         # (B, 55, 3)


class SMPLXGNM(nn.Module):
    def __init__(self, model_path: str, num_betas: int = 10, use_pca: bool = False, num_pca_comps: int = 12,
                 flat_hand_mean: bool = True, jaw_mode: str = 'gnm', dtype: torch.dtype = torch.float32):
        """model_path: the smplx_gnm.npz the build script made (or its folder, e.g. models/neutral). num_betas: SMPL-X shape components used (up to 300).
        use_pca / num_pca_comps / flat_hand_mean: SMPL-X's hand pose options (defaults: full 45-D axis-angle hands, flat at zero, so
        that all-zero parameters give the template). jaw_mode: 'gnm' maps jaw_pose to GNM's lower-face expression (the default),
        'ignore' drops jaw_pose (the jaw then comes from gnm_expression only)."""
        super().__init__()
        if os.path.isdir(model_path):
            model_path = os.path.join(model_path, 'smplx_gnm.npz')
        z = np.load(model_path, allow_pickle=True)
        if int(z['format_version']) != 2:
            raise ValueError(f'{model_path}: unknown model format {z["format_version"]}')
        if jaw_mode not in ('gnm', 'ignore'):
            raise ValueError("jaw_mode is 'gnm' or 'ignore'")
        self.num_betas, self.use_pca, self.num_pca_comps, self.flat_hand_mean, self.jaw_mode = (
            num_betas, use_pca, num_pca_comps, flat_hand_mean, jaw_mode)
        T = lambda k: torch.as_tensor(np.asarray(z[k]), dtype=dtype)
        I = lambda k: torch.as_tensor(np.asarray(z[k]).astype(np.int64))
        nb = int(z['n_body'])
        self.n_body = nb
        self.gender, self.gnm_version = str(z['gender']), str(z['gnm_version'])
        self.parents = [int(p) for p in z['parents']]
        self.identity_names = [str(x) for x in z['identity_names']]
        self.expression_names = [str(x) for x in z['expression_names']]
        self.part_names = [str(x) for x in z['part_names']]
        self.material_names = [str(x) for x in z['material_names']]
        reg = lambda name, x: self.register_buffer(name, x, persistent=False)
        reg('faces', I('faces'))
        reg('vertex_part', I('vertex_part'))
        # the eyes' layers (none, cornea, sclera, iris, pupil); GNM's cornea is a transparent shell over the eyeball
        nv = int(np.asarray(z['vertex_part']).shape[0])
        self.eye_layer_names = [str(x) for x in z['eye_layer_names']] if 'eye_layer_names' in z.files else ['none', 'cornea', 'sclera', 'iris', 'pupil']
        reg('vertex_eye_layer', I('vertex_eye_layer') if 'vertex_eye_layer' in z.files else torch.zeros(nv, dtype=torch.int64))
        cornea_face = (self.vertex_eye_layer[self.faces] == 1).all(1)
        reg('render_faces', self.faces[~cornea_face])
        reg('face_uvs', T('face_uvs'))
        reg('face_material', I('face_material'))
        # body (SMPL-X's kept vertices)
        reg('v_body', T('v_body'))
        reg('shapedirs_body', T('shapedirs_body')[..., :num_betas].permute(2, 0, 1).reshape(num_betas, -1).contiguous())
        reg('posedirs_body', T('posedirs_body').permute(2, 0, 1).reshape(486, -1).contiguous())
        # head (GNM's kept vertices). Models with an attached band (band_vertices) blend it onto SMPL-X's posed surface below; the
        # first models added SMPL-X's shape bases on the band instead
        attached = 'band_vertices' in z.files
        a = np.asarray(z['band_a'])
        band = np.zeros(0, np.int64) if attached else np.where(a > 0)[0]
        reg('band_idx', torch.as_tensor(band))
        reg('v_head', T('v_head'))
        reg('shapedirs_band', T('shapedirs_head')[band][..., :num_betas].permute(2, 0, 1).reshape(num_betas, -1).contiguous())
        skin_idx = np.where(np.asarray(z['head_skin']))[0]
        reg('skin_idx', torch.as_tensor(skin_idx))
        reg('posedirs_skin', T('posedirs_head')[skin_idx].permute(2, 0, 1).reshape(486, -1).contiguous())
        reg('head_follow', T('head_follow'))
        # the seam: GNM's border points that lie on SMPL-X's ring edges, kept at the same fraction of the posed edge
        if 'seam_vertices' in z.files:
            reg('seam_v', I('seam_vertices'))
            reg('seam_a', I('seam_a'))
            reg('seam_b', I('seam_b'))
            reg('seam_t', T('seam_t')[:, None])
        else:
            for k_ in ('seam_v', 'seam_a', 'seam_b'):
                reg(k_, torch.zeros(0, dtype=torch.int64))
            reg('seam_t', torch.zeros(0, 1, dtype=dtype))
        reg('identity_basis', T('identity_basis_head').reshape(len(self.identity_names), -1))
        reg('expression_basis', T('expression_basis_head').reshape(len(self.expression_names), -1))
        reg('gnm_eye_correctives', T('gnm_pose_correctives_head')[18:].reshape(18, -1))
        if attached:
            reg('band_v', I('band_vertices'))
            reg('band_alpha', T('band_alpha')[:, None])
            reg('band_attach', I('band_attach'))
            reg('band_bary', T('band_bary'))
            reg('v_ghost', T('v_ghost'))
            reg('shapedirs_ghost', T('shapedirs_ghost')[..., :num_betas].permute(2, 0, 1).reshape(num_betas, -1).contiguous())
            reg('posedirs_ghost', T('posedirs_ghost').permute(2, 0, 1).reshape(486, -1).contiguous())
            w_ghost = T('weights_ghost')
        else:
            reg('band_v', torch.zeros(0, dtype=torch.int64))
            reg('band_alpha', torch.zeros(0, 1, dtype=dtype))
            reg('band_attach', torch.zeros(0, 3, dtype=torch.int64))
            reg('band_bary', torch.zeros(0, 3, dtype=dtype))
            reg('v_ghost', torch.zeros(0, 3, dtype=dtype))
            reg('shapedirs_ghost', torch.zeros(num_betas, 0, dtype=dtype))
            reg('posedirs_ghost', torch.zeros(486, 0, dtype=dtype))
            w_ghost = torch.zeros(0, T('weights_body').shape[1], dtype=dtype)
        self.n_out = int(np.asarray(z['v_body']).shape[0] + np.asarray(z['v_head']).shape[0])
        reg('weights', torch.cat([T('weights_body'), T('weights_head'), w_ghost], 0))
        # joints
        reg('J_template', T('J_template'))
        reg('J_shapedirs', T('J_shapedirs')[..., :num_betas])
        reg('eye_joints_template', T('eye_joints_template'))
        reg('eye_joints_identity', T('eye_joints_identity'))
        reg('gnm_joint_map', I('gnm_joint_map'))
        reg('align_R', T('align_R'))
        reg('identity_offset', T('identity_offset'))
        # the jaw map
        reg('jaw_map', T('jaw_map'))
        reg('jaw_lower_idx', I('jaw_lower_idx'))
        # hands
        for k in ('hands_components_l', 'hands_components_r', 'hands_mean_l', 'hands_mean_r'):
            reg(k, T(k))
        reg('landmarks_idx', I('landmarks68_idx'))
        reg('landmarks_w', T('landmarks68_w'))
        self.num_vertices = nb + len(z['v_head'])

    # ------------------------------------------------------------------ helpers
    @property
    def identity_dim(self):
        return len(self.identity_names)

    @property
    def expression_dim(self):
        return len(self.expression_names)

    def gnm_identity_from_absolute(self, identity_abs: torch.Tensor) -> torch.Tensor:
        """GNM identity coefficients relative to GNM's own mean (e.g. from GNM's identity sampler) -> this model's gnm_identity, which
        is relative to the head fitted to SMPL-X's template."""
        return identity_abs - self.identity_offset

    def jaw_to_expression(self, jaw_pose: torch.Tensor) -> torch.Tensor:
        """SMPL-X jaw rotations (B, 3) -> GNM lower-face coefficients (B, 150) (the map fitted at build time)."""
        x, y, z = jaw_pose[:, 0], jaw_pose[:, 1], jaw_pose[:, 2]
        feat = torch.stack([x, y, z, x * x, y * y, z * z, x * y, x * z, y * z, x * x * x], -1)
        return feat @ self.jaw_map

    # ------------------------------------------------------------------ forward
    def forward(self, betas=None, global_orient=None, body_pose=None, left_hand_pose=None, right_hand_pose=None, transl=None,
                jaw_pose=None, leye_pose=None, reye_pose=None, gnm_identity=None, gnm_expression=None) -> SMPLXGNMOutput:
        args = [betas, global_orient, body_pose, left_hand_pose, right_hand_pose, transl, jaw_pose, leye_pose, reye_pose,
                gnm_identity, gnm_expression]
        B = next((x.shape[0] for x in args if x is not None), 1)
        dev, dt = self.v_body.device, self.v_body.dtype
        Z = lambda n: torch.zeros(B, n, device=dev, dtype=dt)
        nh = self.num_pca_comps if self.use_pca else 45
        betas = Z(self.num_betas) if betas is None else betas
        global_orient = Z(3) if global_orient is None else global_orient
        body_pose = Z(63) if body_pose is None else body_pose
        lh = Z(nh) if left_hand_pose is None else left_hand_pose
        rh = Z(nh) if right_hand_pose is None else right_hand_pose
        transl = Z(3) if transl is None else transl
        jaw_pose = Z(3) if jaw_pose is None else jaw_pose
        leye_pose = Z(3) if leye_pose is None else leye_pose
        reye_pose = Z(3) if reye_pose is None else reye_pose
        psi = Z(self.identity_dim) if gnm_identity is None else gnm_identity
        eps = Z(self.expression_dim) if gnm_expression is None else gnm_expression
        if self.use_pca:
            lh = lh @ self.hands_components_l[:self.num_pca_comps]
            rh = rh @ self.hands_components_r[:self.num_pca_comps]
        if not self.flat_hand_mean:
            lh, rh = lh + self.hands_mean_l, rh + self.hands_mean_r
        full_pose = torch.cat([global_orient, body_pose, jaw_pose, leye_pose, reye_pose, lh, rh], 1).reshape(B, 55, 3)
        if self.jaw_mode == 'gnm':
            eps = eps.index_add(1, self.jaw_lower_idx, self.jaw_to_expression(jaw_pose))
        R = batch_rodrigues(full_pose)
        eye3 = torch.eye(3, device=dev, dtype=dt)
        pose_feat = (R[:, 1:] - eye3).reshape(B, -1)
        # joints: SMPL-X's, with GNM's eyeball centres for the eye joints; the head follows SMPL-X's head joint
        J = self.J_template + torch.einsum('bk,jdk->bjd', betas, self.J_shapedirs)
        dhead = J[:, HEAD] - self.J_template[HEAD]
        eyes = self.eye_joints_template + torch.einsum('bi,ijd->bjd', psi, self.eye_joints_identity) + dhead[:, None]
        J = torch.cat([J[:, :LEFT_EYE], eyes, J[:, RIGHT_EYE + 1:]], 1)
        # bind-pose vertices
        vb = self.v_body + (betas @ self.shapedirs_body + pose_feat @ self.posedirs_body).reshape(B, -1, 3)
        vh = (self.v_head + self.head_follow[:, None] * dhead[:, None]
              + (psi @ self.identity_basis + eps @ self.expression_basis).reshape(B, -1, 3))
        Rg = self.align_R.T @ R[:, self.gnm_joint_map[2:]] @ self.align_R        # the eye rotations in GNM's frame (its eyelid correctives)
        vh = vh + ((Rg - eye3).reshape(B, -1) @ self.gnm_eye_correctives).reshape(B, -1, 3)
        vh = vh.index_add(1, self.band_idx, (betas @ self.shapedirs_band).reshape(B, -1, 3))
        vh = vh.index_add(1, self.skin_idx, (pose_feat @ self.posedirs_skin).reshape(B, -1, 3))
        vg = self.v_ghost + (betas @ self.shapedirs_ghost + pose_feat @ self.posedirs_ghost).reshape(B, -1, 3)
        v = torch.cat([vb, vh, vg], 1)
        A, Jp = rigid_transforms(R, J, self.parents)
        verts = skin(v, self.weights, A)
        if len(self.band_v):
            # the band: from GNM's posed position to the same point of SMPL-X's posed surface, by alpha (1 at the seam)
            on_smplx = (verts[:, self.band_attach] * self.band_bary[None, :, :, None]).sum(2)
            verts = verts.index_copy(1, self.band_v, (1 - self.band_alpha) * verts[:, self.band_v] + self.band_alpha * on_smplx)
        if len(self.seam_v):
            on_edge = (1 - self.seam_t) * verts[:, self.seam_a] + self.seam_t * verts[:, self.seam_b]
            verts = verts.index_copy(1, self.seam_v, on_edge)
        verts = verts[:, :self.n_out] + transl[:, None]
        lm = (self.landmarks_w[..., None] * verts[:, self.landmarks_idx]).sum(2)
        return SMPLXGNMOutput(vertices=verts, joints=Jp + transl[:, None], landmarks=lm, gnm_expression=eps, full_pose=full_pose)
