#!/usr/bin/env python3
"""Minimal standalone zero-shot MHR -> Google GNM Body V4 inference script.

Takes any `.npz` file containing Meta MHR parameters:
  - `shape` (45,) or (1, 45) — MHR identity shape blendshapes
  - `mhr_params` (T, 204)    — full MHR parameters [pose_130, scale_74], OR
  - `pose_130` (T, 130) + `scale_74` (74,)

Outputs native Google GNM Body V4 parameters (ΔV_canon = 0) in ~5 ms on GPU:
  - `z_skel` (61,), `id_body` (100,), `id_hand` (8,), `gnm_body_identity` (id_dim,)
  - `canonical_verts` (37105, 3), `canonical_joints` (64, 3)
  - `gnm_body_rotations` (T, 64, 3), `gnm_body_translation` (T, 3)
  - `verts_posed` (T, 37105, 3), `joints_posed` (T, 64, 3), `triangles` (F, 3)

Example:
  python3 src/zeroshot_infer.py \
      --input-npz my_mhr_sequence.npz \
      --output-npz gnm_body_output.npz \
      --static-npz ./assets/gnm_body_v4_static.npz \
      --mhr-pt ./assets/mhr_model.pt \
      --model-dir ./checkpoints
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

try:
    from .gnm_body_torch import GNMBodyV4Torch
    from .mhr_to_gnm_model import (
        DEFAULT_MHR_PT,
        DEFAULT_MODEL_DIR,
        DEFAULT_STATIC_NPZ,
        MHR2GNMIdentityNet,
        MHR2GNMPoseNet,
        build_pose_features,
        extract_mhr_identity_features,
        get_mhr_joint_names,
    )
except ImportError:
    from gnm_body_torch import GNMBodyV4Torch
    from mhr_to_gnm_model import (
        DEFAULT_MHR_PT,
        DEFAULT_MODEL_DIR,
        DEFAULT_STATIC_NPZ,
        MHR2GNMIdentityNet,
        MHR2GNMPoseNet,
        build_pose_features,
        extract_mhr_identity_features,
        get_mhr_joint_names,
    )


@torch.no_grad()
def transfer_mhr_to_gnm_zeroshot(
    shape_45: torch.Tensor,
    pose_130: torch.Tensor,
    scale_74: torch.Tensor,
    gb: GNMBodyV4Torch,
    mhr_rig: torch.nn.Module,
    id_net: MHR2GNMIdentityNet,
    pose_net: MHR2GNMPoseNet,
    mhr_apose_130: torch.Tensor,
    R_mhr_root_rest: torch.Tensor,
    mhr_j_dict: dict[str, int],
    expr_gnm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Pure zero-shot neural transfer: MHR (shape_45, pose_130, scale_74) -> GNM Body V4 (ΔV_canon = 0).

    Args:
        shape_45: (1, 45) canonical MHR shape parameters.
        pose_130: (T, 130) per-frame MHR body + hand pose parameters.
        scale_74: (1, 74) canonical MHR skeletal scale parameters.
        gb: Loaded `GNMBodyV4Torch` instance.
        mhr_rig: Loaded TorchScript MHR model (`mhr_model.pt`).
        id_net: Loaded `MHR2GNMIdentityNet`.
        pose_net: Loaded `MHR2GNMPoseNet`.
        mhr_apose_130: (130,) static MHR pose aligned to GNM Body V4 neutral A-pose.
        R_mhr_root_rest: (3, 3) MHR rest root rotation matrix from `mhr2gnm_pose.pt`.
        mhr_j_dict: Mapping from MHR joint name -> joint index [0..126].
        expr_gnm: Optional (T, E) native GNM facial expression weights.

    Returns:
        Dictionary of native GNM Body V4 identity, pose, and posed mesh tensors.
    """
    device = shape_45.device
    T = pose_130.shape[0]
    if shape_45.ndim == 1:
        shape_45 = shape_45.unsqueeze(0)
    if scale_74.ndim == 1:
        scale_74 = scale_74.unsqueeze(0)

    # 1. Pure Identity Transfer (canonical pose-invariant MHR -> GNM identity, ΔV_canon = 0)
    z_expr1 = torch.zeros((1, 72), device=device, dtype=shape_45.dtype)
    _, sk_rest = mhr_rig(shape_45, torch.cat([mhr_apose_130.unsqueeze(0), scale_74], dim=-1), z_expr1)
    jm_rest = sk_rest[:, :, :3] * 0.01
    id_feats = extract_mhr_identity_features(shape_45, scale_74, jm_rest, mhr_j_dict)
    z_skel, id_body, id_hand = id_net(id_feats)
    id_vec = gb.build_identity_batch(z_skel, id_body, id_hand)[0]
    v_canon, j_canon = gb.bind_pose(id_vec)

    # 2. Pure SO(3)-Equivariant Pose + Wrist-Local 30-Digit Transfer
    sh_b = shape_45.expand(T, -1)
    sc_b = scale_74.expand(T, -1)
    mp_b = torch.cat([pose_130, sc_b], dim=-1)
    _, sk_posed = mhr_rig(sh_b, mp_b, torch.zeros((T, 72), device=device, dtype=shape_45.dtype))
    jm_posed = sk_posed[:, :, :3] * 0.01

    b_feat, rh_feat, lh_feat, R_glob = build_pose_features(
        pose_130, sk_posed, z_skel.expand(T, -1), mhr_j_dict, R_mhr_root_rest
    )
    tr_base = jm_posed[:, mhr_j_dict["root"], :] - j_canon[0:1, :]
    rotations, translation = pose_net(b_feat, rh_feat, lh_feat, tr_base, R_glob, gb.bone_orient[0])

    # 3. Native GNM Body V4 Forward Kinematics + Twist Rig + LBS
    verts_posed, joints_posed = gb.forward_batch(v_canon, j_canon, rotations, translation, expr=expr_gnm)

    return {
        "z_skel": z_skel[0],
        "id_body": id_body[0],
        "id_hand": id_hand[0],
        "gnm_body_identity": id_vec,
        "canonical_verts": v_canon,
        "canonical_joints": j_canon,
        "gnm_body_rotations": rotations,
        "gnm_body_translation": translation,
        "verts_posed": verts_posed,
        "joints_posed": joints_posed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone zero-shot MHR -> Google GNM Body V4 transfer")
    parser.add_argument("--input-npz", type=Path, required=True, help="Input .npz with `shape` (45,) and `mhr_params` (T, 204) or `pose_130` + `scale_74`")
    parser.add_argument("--output-npz", type=Path, required=True, help="Output .npz path for GNM Body V4 parameters & posed mesh")
    parser.add_argument("--static-npz", type=Path, default=DEFAULT_STATIC_NPZ, help="Path to gnm_body_v4_static.npz")
    parser.add_argument("--mhr-pt", type=Path, default=DEFAULT_MHR_PT, help="Path to TorchScript mhr_model.pt")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory containing the 3 checkpoints")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    gb = GNMBodyV4Torch(args.static_npz, device)
    mhr = torch.jit.load(str(args.mhr_pt), map_location=device)
    mhr.eval()
    mhr_jnames = get_mhr_joint_names(mhr)
    mhr_j_dict = {n: i for i, n in enumerate(mhr_jnames)}

    corr_d = np.load(args.model_dir / "mhr_gnm_correspondence.npz", allow_pickle=False)
    mhr_apose_130 = torch.from_numpy(corr_d["mhr_apose_130"].astype(np.float32)).to(device)

    id_ckpt = torch.load(args.model_dir / "mhr2gnm_identity.pt", map_location=device, weights_only=True)
    id_net = MHR2GNMIdentityNet(
        in_dim=id_ckpt["in_dim"], hidden=id_ckpt["hidden"], n_blocks=id_ckpt["n_blocks"]
    ).to(device)
    id_net.load_state_dict(id_ckpt["state_dict"])
    id_net.eval()

    pose_ckpt = torch.load(args.model_dir / "mhr2gnm_pose.pt", map_location=device, weights_only=True)
    pose_net = MHR2GNMPoseNet(
        body_in_dim=pose_ckpt["body_in_dim"], hand_in_dim=pose_ckpt["hand_in_dim"], gb_joint_names=gb.joint_names
    ).to(device)
    pose_net.load_state_dict(pose_ckpt["state_dict"])
    pose_net.eval()
    R_mhr_root_rest = pose_ckpt["R_mhr_root_rest"].to(device)

    inp = np.load(args.input_npz, allow_pickle=False)
    if "shape" in inp:
        shape_np = inp["shape"].astype(np.float32)
    elif "canonical_shape" in inp:
        shape_np = inp["canonical_shape"].astype(np.float32)
    else:
        raise KeyError("Input .npz must contain `shape` or `canonical_shape` (45,).")
    if shape_np.ndim == 2:
        shape_np = shape_np[0]

    if "mhr_params" in inp:
        mp = inp["mhr_params"].astype(np.float32)
        pose_np = mp[:, :130]
        scale_np = mp[0, 130:204]
    else:
        pose_np = inp["pose_130"].astype(np.float32)
        scale_np = inp["scale_74"].astype(np.float32)
        if scale_np.ndim == 2:
            scale_np = scale_np[0]

    shape_t = torch.from_numpy(shape_np).to(device)
    pose_t = torch.from_numpy(pose_np).to(device)
    scale_t = torch.from_numpy(scale_np).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = transfer_mhr_to_gnm_zeroshot(
        shape_t, pose_t, scale_t, gb, mhr, id_net, pose_net, mhr_apose_130, R_mhr_root_rest, mhr_j_dict
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in out.items()}
    save_dict["triangles"] = gb.triangles.astype(np.int32)
    np.savez_compressed(args.output_npz, **save_dict)
    print(f"Transferred {len(pose_np)} frames in {dt_ms:.2f} ms -> {args.output_npz}")


if __name__ == "__main__":
    main()
