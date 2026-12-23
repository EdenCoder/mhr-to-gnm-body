#!/usr/bin/env python3
"""Differentiable SO(3) Math & Native PyTorch Google GNM Body V4 Forward Kinematics + LBS."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

_SMALL_HALF_ANGLE_SQ = 1e-6


def axis_angle_to_rotmat(aa: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: axis-angle (..., 3) -> rotation matrix (..., 3, 3)."""
    theta2 = torch.sum(aa * aa, dim=-1, keepdim=True)
    small = theta2 < 1e-6
    safe_t2 = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(safe_t2)
    A = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / safe_t2)
    rx, ry, rz = aa[..., 0], aa[..., 1], aa[..., 2]
    z = torch.zeros_like(rx)
    K = torch.stack([
        torch.stack([z, -rz, ry], dim=-1),
        torch.stack([rz, z, -rx], dim=-1),
        torch.stack([-ry, rx, z], dim=-1),
    ], dim=-2)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
    return eye + A[..., None] * K + B[..., None] * (K @ K)


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Continuous 6D rotation representation (..., 6) -> rotation matrix (..., 3, 3)."""
    a1 = x[..., 0:3]
    a2 = x[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-7)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-7)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def rotmat_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Stable differentiable SO(3) log map via unit quaternion (Shepperd's method)."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    q0 = torch.stack([1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22], dim=-1)
    cands = torch.stack([q0, q1, q2, q3], dim=-2)
    norms = torch.sum(cands * cands, dim=-1)
    best = torch.argmax(norms, dim=-1, keepdim=True).unsqueeze(-1).expand(*R.shape[:-2], 1, 4)
    q = torch.gather(cands, -2, best).squeeze(-2)
    q = F.normalize(q, dim=-1, eps=1e-8)
    sign = torch.where(q[..., :1] < 0, -torch.ones_like(q[..., :1]), torch.ones_like(q[..., :1]))
    q = q * sign
    w = q[..., 0].clamp(-1.0, 1.0)
    v = q[..., 1:4]
    v_norm = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-12)
    small = v_norm < 1e-4
    angle = 2.0 * torch.atan2(v_norm, w.unsqueeze(-1).clamp(min=1e-7))
    scale = torch.where(small, 2.0 / w.unsqueeze(-1).clamp(min=1e-7), angle / v_norm)
    return v * scale


def quat_xyzw_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert xyzw unit quaternion (..., 4) -> rotation matrix (..., 3, 3)."""
    q = F.normalize(q, dim=-1, eps=1e-8)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


def twist_angles_torch(rotations: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """Extract swing-twist axial angle around unit `axes` from axis-angle `rotations`."""
    h2 = 0.25 * torch.sum(rotations * rotations, dim=-1)
    small = h2 <= _SMALL_HALF_ANGLE_SQ
    safe_h2 = torch.where(small, torch.ones_like(h2), h2)
    h = torch.sqrt(safe_h2)
    real = torch.where(small, 1.0 - h2 * (0.5 - h2 / 24.0), torch.cos(h))
    imag_scale = torch.where(small, 0.5 * (1.0 - h2 * (1.0 / 6.0 - h2 / 120.0)), 0.5 * torch.sin(h) / h)
    along = imag_scale * torch.sum(rotations * axes, dim=-1)
    return 2.0 * torch.atan2(along, real)


class GNMBodyV4Torch(nn.Module):
    """Differentiable PyTorch implementation of Google GNM Body V4 (37,105 verts, 64 joints + twist rig)."""

    def __init__(self, static_npz: Path, device: torch.device):
        super().__init__()
        d = np.load(static_npz, allow_pickle=False)
        self.device = device
        self.register_buffer("tmpl_v", torch.from_numpy(d["template_vertex_positions"]).to(device))
        self.register_buffer("v_id_basis", torch.from_numpy(d["vertex_identity_basis"]).to(device))
        self.register_buffer("expr_basis", torch.from_numpy(d["expression_basis"]).to(device))
        self.register_buffer("tmpl_j", torch.from_numpy(d["template_joint_positions"]).to(device))
        self.register_buffer("j_id_basis", torch.from_numpy(d["joint_identity_basis"]).to(device))
        self.register_buffer("bone_orient", torch.from_numpy(d["bone_aligned_template_joint_orientations"]).to(device))
        self.register_buffer("skel_map", torch.from_numpy(d["skeletal_pca_mapping"]).to(device))
        self.register_buffer("rig_weights", torch.from_numpy(d["rig_skinning_weights"]).to(device))

        self.joint_parents = [int(x) for x in d["joint_parent_indices"]]
        self.joint_names = [str(x) for x in d["joint_names"]]
        self.triangles = d["triangles"].astype(np.int32)
        self.register_buffer("faces_t", torch.from_numpy(self.triangles.astype(np.int64)).to(device))
        self.vg_names = [str(x) for x in d["vertex_group_names"]]
        self.vg = {n: d["vertex_groups"][i] > 0.5 for i, n in enumerate(self.vg_names)}
        self.num_joints = len(self.joint_names)
        self.num_verts = self.tmpl_v.shape[0]
        self.id_dim = self.v_id_basis.shape[0]

        self.register_buffer("idx_skel", torch.from_numpy(d["idx_skel"].astype(np.int64)).to(device))
        self.register_buffer("idx_body", torch.from_numpy(d["idx_body"].astype(np.int64)).to(device))
        self.register_buffer("idx_face", torch.from_numpy(d["idx_face"].astype(np.int64)).to(device))
        self.register_buffer("idx_teeth", torch.from_numpy(d["idx_teeth"].astype(np.int64)).to(device))
        self.register_buffer("idx_hand", torch.from_numpy(d["idx_hand"].astype(np.int64)).to(device))
        self.register_buffer("idx_eyes", torch.from_numpy(d["idx_eyes"].astype(np.int64)).to(device))

        ctrl_idx = d["rig_control_joint_indices"].astype(np.int64)
        drv_idx = d["rig_twist_driver_indices"].astype(np.int64)
        twist_frac = d["rig_twist_fractions"].astype(np.float32)
        has_drv = drv_idx != -1
        followed = ctrl_idx[has_drv]
        drivers = drv_idx[has_drv]
        scales = twist_frac[has_drv] - (drivers == followed).astype(np.float32)
        out_idx = np.where(has_drv, self.num_joints + np.cumsum(has_drv, dtype=np.int64) - 1, ctrl_idx)

        self.register_buffer("ctrl_idx", torch.from_numpy(ctrl_idx).to(device))
        self.register_buffer("followed_idx", torch.from_numpy(followed).to(device))
        self.register_buffer("driver_idx", torch.from_numpy(drivers).to(device))
        self.register_buffer("twist_scales", torch.from_numpy(scales).to(device))
        self.register_buffer("twist_axes", self.bone_orient[self.followed_idx, :, 2])
        self.register_buffer("out_idx", torch.from_numpy(out_idx).to(device))

        # Per-control-joint skinning weights (37105, 64) for semantic part partitioning
        gw = np.zeros((self.num_verts, self.num_joints), dtype=np.float32)
        rw_np = d["rig_skinning_weights"]
        for di, cj in enumerate(ctrl_idx):
            gw[:, cj] += rw_np[di]
        self.ctrl_weights_np = gw

        # Mesh Laplacian edges + bilateral mirror correspondence + id_body asymmetry scores
        f = self.triangles
        edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
        edges = np.concatenate([edges, edges[:, ::-1]], axis=0)
        edges = np.unique(edges, axis=0)
        deg = np.bincount(edges[:, 0], minlength=self.num_verts).astype(np.float32)
        self.register_buffer("lap_src", torch.from_numpy(edges[:, 0].astype(np.int64)).to(device))
        self.register_buffer("lap_dst", torch.from_numpy(edges[:, 1].astype(np.int64)).to(device))
        self.register_buffer("lap_inv_deg", torch.from_numpy(1.0 / np.maximum(deg, 1.0)).to(device))

        tv_np = d["template_vertex_positions"]
        tv_mir = tv_np.copy()
        tv_mir[:, 0] *= -1.0
        _, mir_idx = cKDTree(tv_np).query(tv_mir)
        self.register_buffer("mirror_idx", torch.from_numpy(mir_idx.astype(np.int64)).to(device))

        # Asymmetry ratio of each id_body mode (0=symmetric, >0.5=asymmetric)
        vb_np = d["vertex_identity_basis"]
        ib_np = d["idx_body"]
        asym = np.zeros((len(ib_np),), dtype=np.float32)
        for k, idx_m in enumerate(ib_np):
            disp = vb_np[idx_m]
            dm = disp[mir_idx].copy()
            dm[:, 0] *= -1.0
            asym[k] = np.linalg.norm(disp - dm) / (np.linalg.norm(disp) + 1e-8)
        self.register_buffer("body_mode_asym", torch.from_numpy(asym).to(device))

    def build_identity_batch(
        self,
        z_skel: torch.Tensor,
        id_body: torch.Tensor,
        id_hand: torch.Tensor,
        id_face: torch.Tensor | None = None,
        id_teeth: torch.Tensor | None = None,
        id_eyes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = z_skel.shape[0]
        id_vec = z_skel.new_zeros((B, self.id_dim))
        id_vec[:, self.idx_skel] = z_skel @ self.skel_map
        id_vec[:, self.idx_body] = id_body
        id_vec[:, self.idx_hand] = id_hand
        if id_face is not None:
            id_vec[:, self.idx_face] = id_face
        if id_teeth is not None:
            id_vec[:, self.idx_teeth] = id_teeth
        if id_eyes is not None:
            id_vec[:, self.idx_eyes] = id_eyes
        return id_vec

    def bind_pose(self, id_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if id_vec.ndim == 1:
            v_id = self.tmpl_v + torch.einsum("i,ivc->vc", id_vec, self.v_id_basis)
            j_id = self.tmpl_j + torch.einsum("i,ijc->jc", id_vec, self.j_id_basis)
            return v_id, j_id
        v_id = self.tmpl_v.unsqueeze(0) + torch.einsum("bi,ivc->bvc", id_vec, self.v_id_basis)
        j_id = self.tmpl_j.unsqueeze(0) + torch.einsum("bi,ijc->bjc", id_vec, self.j_id_basis)
        return v_id, j_id

    def forward_batch(
        self,
        v_id: torch.Tensor,
        j_id: torch.Tensor,
        rotations: torch.Tensor,
        translation: torch.Tensor,
        expr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward kinematics + procedural twist rig + LBS.

        Supports both shared (V, 3)/(J, 3) or per-sample (B, V, 3)/(B, J, 3) bind pose.
        """
        B = rotations.shape[0]
        if v_id.ndim == 2:
            v_local = v_id.unsqueeze(0).expand(B, -1, -1)
            j_b = j_id.unsqueeze(0).expand(B, -1, -1)
        else:
            v_local = v_id
            j_b = j_id
        if expr is not None:
            v_local = v_local + torch.einsum("be,evc->bvc", expr, self.expr_basis)

        rot_w = torch.einsum("jmn,bjn->bjm", self.bone_orient, rotations)
        R_loc = axis_angle_to_rotmat(rot_w)

        R_list: list[torch.Tensor] = [None] * self.num_joints  # type: ignore
        t_list: list[torch.Tensor] = [None] * self.num_joints  # type: ignore
        R_list[0] = R_loc[:, 0]
        t_list[0] = j_b[:, 0] + translation
        for j in range(1, self.num_joints):
            p = self.joint_parents[j]
            Rp = R_list[p]
            tp = t_list[p]
            rel = (j_b[:, j] - j_b[:, p]).unsqueeze(-1)
            R_list[j] = Rp @ R_loc[:, j]
            t_list[j] = tp + (Rp @ rel).squeeze(-1)

        R_ctrl = torch.stack(R_list, dim=1)
        t_ctrl = torch.stack(t_list, dim=1)

        drv_rots = rot_w[:, self.driver_idx, :]
        drv_tw = twist_angles_torch(drv_rots, self.twist_axes.unsqueeze(0))
        tw_R = axis_angle_to_rotmat(
            self.twist_axes.unsqueeze(0) * (self.twist_scales.unsqueeze(0) * drv_tw).unsqueeze(-1)
        )
        R_foll = R_ctrl[:, self.followed_idx]
        t_foll = t_ctrl[:, self.followed_idx]
        R_comb = torch.cat([R_ctrl, R_foll @ tw_R], dim=1)
        t_comb = torch.cat([t_ctrl, t_foll], dim=1)
        R_def = R_comb[:, self.out_idx]
        t_def = t_comb[:, self.out_idx]

        j_def = j_b[:, self.ctrl_idx]
        deltas = torch.einsum("bdmn,bdn->bdm", R_def, j_def)
        t_b2w = t_def - deltas
        per_v_R = torch.einsum("dv,bdmn->bvmn", self.rig_weights, R_def)
        per_v_t = torch.einsum("dv,bdm->bvm", self.rig_weights, t_b2w)
        v_world = torch.einsum("bvmn,bvn->bvm", per_v_R, v_local) + per_v_t
        return v_world, t_ctrl

    def laplacian_loss_batch(self, delta_v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """delta_v: (B, V, 3) -> mean squared uniform Laplacian."""
        B, V, C = delta_v.shape
        nbr = torch.zeros_like(delta_v)
        src = self.lap_src.view(1, -1, 1).expand(B, -1, C)
        dst_vals = delta_v[:, self.lap_dst, :]
        nbr.scatter_add_(1, src, dst_vals)
        lap = delta_v - nbr * self.lap_inv_deg.view(1, V, 1)
        if mask is not None:
            lap = lap[:, mask, :]
        return torch.mean(lap * lap)

    def vertex_normals_batch(self, verts: torch.Tensor) -> torch.Tensor:
        """verts: (B, V, 3) -> unit vertex normals (B, V, 3)."""
        B, V, _ = verts.shape
        f = self.faces_t
        v0 = verts[:, f[:, 0]]
        v1 = verts[:, f[:, 1]]
        v2 = verts[:, f[:, 2]]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        vn = torch.zeros_like(verts)
        for k in range(3):
            idx = f[:, k].view(1, -1, 1).expand(B, -1, 3)
            vn.scatter_add_(1, idx, fn)
        return F.normalize(vn, dim=-1, eps=1e-7)
