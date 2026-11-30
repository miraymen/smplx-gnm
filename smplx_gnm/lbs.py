"""Batched rotations and linear blend skinning (PyTorch)."""
from __future__ import annotations

import torch


def batch_rodrigues(aa: torch.Tensor) -> torch.Tensor:
    """Axis-angle (..., 3) to rotation matrices (..., 3, 3); differentiable at zero."""
    angle = torch.sqrt((aa * aa).sum(-1, keepdim=True) + 1e-16)
    axis = aa / angle
    c, s = torch.cos(angle)[..., None], torch.sin(angle)[..., None]
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(aa.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand(aa.shape[:-1] + (3, 3))
    return eye + s * K + (1 - c) * (K @ K)


def rigid_transforms(rot: torch.Tensor, joints: torch.Tensor, parents: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """World transforms of every joint (B, J, 4, 4) relative to the bind pose, and the posed joints (B, J, 3).
    rot (B, J, 3, 3) local rotations, joints (B, J, 3) bind-pose positions, parents (J,) with the root's parent < 0."""
    B, J = joints.shape[:2]
    rel = joints.clone()
    par = torch.tensor([max(p, 0) for p in parents], device=joints.device)
    rel[:, 1:] = joints[:, 1:] - joints[:, par[1:]]
    local = torch.cat([torch.cat([rot, rel[..., None]], -1),
                       torch.tensor([0, 0, 0, 1.0], dtype=rot.dtype, device=rot.device).expand(B, J, 1, 4)], -2)
    chain = [local[:, 0]]
    for j in range(1, J):
        chain.append(chain[parents[j]] @ local[:, j])
    G = torch.stack(chain, 1)
    posed = G[..., :3, 3]
    rest = torch.cat([joints, torch.zeros_like(joints[..., :1])], -1)[..., None]
    A = G - torch.cat([torch.zeros_like(G[..., :3]), G @ rest], -1)
    return A, posed


def skin(v: torch.Tensor, weights: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """v (B, V, 3) bind-pose vertices, weights (V, J), A (B, J, 4, 4) -> skinned vertices (B, V, 3)."""
    B, J = A.shape[:2]
    T = (weights @ A.reshape(B, J, 16)).reshape(B, -1, 4, 4)
    return (T[..., :3, :3] @ v[..., None]).squeeze(-1) + T[..., :3, 3]
