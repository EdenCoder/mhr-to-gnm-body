#!/usr/bin/env python3
"""Separate Identity & Pose+Digit MHR -> Native Google GNM Body V4 Transfer System.

Architecture:
  1. build-correspondence : Aligns MHR neutral template to GNM Body V4 neutral A-pose
     (finds exact static `mhr_apose_for_gnm` so MHR rest == GNM bind pose!) and builds a
     part-aware dense barycentric correspondence map across all 19,284 exterior body +
     arm + palm + 10-individual-finger + leg + foot vertices.
  2. train-identity       : Multi-GPU DDP training of `MHR2GNMIdentityNet`, mapping pure
     MHR identity (shape_45, scale_74 + pose-invariant canonical measurements) -> smooth,
     bilaterally symmetric GNM Body V4 identity (z_skel_61, id_body_100, id_hand_8) with
     ZERO pose leakage and ZERO clothing distortion.
  3. train-pose           : Multi-GPU DDP training of `MHR2GNMPoseNet` (modular BodyPoseHead
     + wrist-local LeftHandDigitHead + RightHandDigitHead), mapping pure MHR pose +
     skeleton vectors -> biomechanically clean GNM Body V4 64-joint rotations + translation
     (zero neck counter-twist, zero finger axial twist, exact 30-phalanx digit articulation).
  4. infer                : Applies the trained separate Identity & Pose models to any MHR-fitted
     sequence, optionally runs fast smooth batched temporal + multi-view GNM facial landmark
     polish (with canonical identity & ΔV_canon=0 100% FROZEN), outputs drop-in
     canonical_rig.npz, motion_121.npz, closeup_motion.npz, and renders statue + multi-view
     overlay QA sheets with full quantitative metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
from torch.nn.parallel import DistributedDataParallel as DDP


DEFAULT_STATIC_NPZ = Path("./assets/gnm_body_v4_static.npz")
DEFAULT_MHR_PT = Path("./assets/mhr_model.pt")
DEFAULT_MODEL_DIR = Path("./checkpoints")

try:
    from .gnm_body_torch import (
        GNMBodyV4Torch,
        axis_angle_to_rotmat,
        quat_xyzw_to_rotmat,
        rot6d_to_rotmat,
        rotmat_to_axis_angle,
        twist_angles_torch,
    )
except ImportError:
    from gnm_body_torch import (
        GNMBodyV4Torch,
        axis_angle_to_rotmat,
        quat_xyzw_to_rotmat,
        rot6d_to_rotmat,
        rotmat_to_axis_angle,
        twist_angles_torch,
    )


# =============================================================================
# 2. Exact Anatomical Joint & Bone-Direction Correspondences (Corrected Thumb!)
# =============================================================================

# NOTE: spine_1..3 are intentionally EXCLUDED from 3D position matching because GNM
# places spine_3 ~100mm lower than MHR c_spine3 (total hips->neck length matches!).
# Spine shape/pose is driven cleanly by dense torso surface + hips->neck->head vector!
JOINT_POS_MAP: list[tuple[str, str, float]] = [
    ("hips", "root", 0.6),
    ("neck", "c_neck", 2.0),
    ("head", "c_head", 2.5),
    ("right_shoulder", "r_clavicle", 0.5),
    ("right_arm", "r_uparm", 2.5),
    ("right_elbow", "r_lowarm", 3.2),
    ("right_hand", "r_wrist", 4.5),
    ("left_shoulder", "l_clavicle", 0.5),
    ("left_arm", "l_uparm", 2.5),
    ("left_elbow", "l_lowarm", 3.2),
    ("left_hand", "l_wrist", 4.5),
    ("right_leg", "r_upleg", 2.0),
    ("right_knee", "r_lowleg", 2.8),
    ("right_foot", "r_foot", 3.2),
    ("right_toe_base", "r_ball", 2.5),
    ("left_leg", "l_upleg", 2.0),
    ("left_knee", "l_lowleg", 2.8),
    ("left_foot", "l_foot", 3.2),
    ("left_toe_base", "l_ball", 2.5),
    # Right hand — EXACT thumb mapping (thumb_1..4 <-> thumb0, thumb2, thumb3, thumb_null!)
    ("right_hand_thumb_1", "r_thumb0", 2.5),
    ("right_hand_thumb_2", "r_thumb2", 3.5),
    ("right_hand_thumb_3", "r_thumb3", 4.5),
    ("right_hand_thumb_4", "r_thumb_null", 6.0),
    ("right_hand_index_1", "r_index1", 3.0),
    ("right_hand_index_2", "r_index2", 4.0),
    ("right_hand_index_3", "r_index3", 5.0),
    ("right_hand_index_4", "r_index_null", 6.5),
    ("right_hand_middle_1", "r_middle1", 3.0),
    ("right_hand_middle_2", "r_middle2", 4.0),
    ("right_hand_middle_3", "r_middle3", 5.0),
    ("right_hand_middle_4", "r_middle_null", 6.5),
    ("right_hand_ring_1", "r_ring1", 3.0),
    ("right_hand_ring_2", "r_ring2", 4.0),
    ("right_hand_ring_3", "r_ring3", 5.0),
    ("right_hand_ring_4", "r_ring_null", 6.5),
    ("right_hand_pinky_1", "r_pinky1", 3.0),
    ("right_hand_pinky_2", "r_pinky2", 4.0),
    ("right_hand_pinky_3", "r_pinky3", 5.0),
    ("right_hand_pinky_4", "r_pinky_null", 6.5),
    # Left hand — EXACT thumb mapping
    ("left_hand_thumb_1", "l_thumb0", 2.5),
    ("left_hand_thumb_2", "l_thumb2", 3.5),
    ("left_hand_thumb_3", "l_thumb3", 4.5),
    ("left_hand_thumb_4", "l_thumb_null", 6.0),
    ("left_hand_index_1", "l_index1", 3.0),
    ("left_hand_index_2", "l_index2", 4.0),
    ("left_hand_index_3", "l_index3", 5.0),
    ("left_hand_index_4", "l_index_null", 6.5),
    ("left_hand_middle_1", "l_middle1", 3.0),
    ("left_hand_middle_2", "l_middle2", 4.0),
    ("left_hand_middle_3", "l_middle3", 5.0),
    ("left_hand_middle_4", "l_middle_null", 6.5),
    ("left_hand_ring_1", "l_ring1", 3.0),
    ("left_hand_ring_2", "l_ring2", 4.0),
    ("left_hand_ring_3", "l_ring3", 5.0),
    ("left_hand_ring_4", "l_ring_null", 6.5),
    ("left_hand_pinky_1", "l_pinky1", 3.0),
    ("left_hand_pinky_2", "l_pinky2", 4.0),
    ("left_hand_pinky_3", "l_pinky3", 5.0),
    ("left_hand_pinky_4", "l_pinky_null", 6.5),
]

# Unit bone-direction pairs: (gnm_a, gnm_b, mhr_a, mhr_b, weight)
BONE_DIR_MAP: list[tuple[str, str, str, str, float]] = [
    ("hips", "neck", "root", "c_neck", 2.5),
    ("neck", "head", "c_neck", "c_head", 2.5),
    ("right_leg", "left_leg", "r_upleg", "l_upleg", 2.5),
    ("right_arm", "left_arm", "r_uparm", "l_uparm", 2.5),
    ("right_arm", "right_elbow", "r_uparm", "r_lowarm", 3.0),
    ("right_elbow", "right_hand", "r_lowarm", "r_wrist", 3.5),
    ("left_arm", "left_elbow", "l_uparm", "l_lowarm", 3.0),
    ("left_elbow", "left_hand", "l_lowarm", "l_wrist", 3.5),
    ("right_leg", "right_knee", "r_upleg", "r_lowleg", 3.0),
    ("right_knee", "right_foot", "r_lowleg", "r_foot", 3.0),
    ("right_foot", "right_toe_base", "r_foot", "r_ball", 3.0),
    ("left_leg", "left_knee", "l_upleg", "l_lowleg", 3.0),
    ("left_knee", "left_foot", "l_lowleg", "l_foot", 3.0),
    ("left_foot", "left_toe_base", "l_foot", "l_ball", 3.0),
    # Palm frame vectors (locks forearm/wrist pronation-supination roll!)
    ("right_hand", "right_hand_index_1", "r_wrist", "r_index1", 4.0),
    ("right_hand", "right_hand_middle_1", "r_wrist", "r_middle1", 4.0),
    ("right_hand", "right_hand_pinky_1", "r_wrist", "r_pinky1", 4.0),
    ("right_hand_index_1", "right_hand_pinky_1", "r_index1", "r_pinky1", 5.0),
    ("left_hand", "left_hand_index_1", "l_wrist", "l_index1", 4.0),
    ("left_hand", "left_hand_middle_1", "l_wrist", "l_middle1", 4.0),
    ("left_hand", "left_hand_pinky_1", "l_wrist", "l_pinky1", 4.0),
    ("left_hand_index_1", "left_hand_pinky_1", "l_index1", "l_pinky1", 5.0),
    # All 30 finger phalanges!
    ("right_hand_thumb_1", "right_hand_thumb_2", "r_thumb0", "r_thumb2", 5.0),
    ("right_hand_thumb_2", "right_hand_thumb_3", "r_thumb2", "r_thumb3", 6.0),
    ("right_hand_thumb_3", "right_hand_thumb_4", "r_thumb3", "r_thumb_null", 6.0),
    ("right_hand_index_1", "right_hand_index_2", "r_index1", "r_index2", 5.5),
    ("right_hand_index_2", "right_hand_index_3", "r_index2", "r_index3", 6.0),
    ("right_hand_index_3", "right_hand_index_4", "r_index3", "r_index_null", 6.0),
    ("right_hand_middle_1", "right_hand_middle_2", "r_middle1", "r_middle2", 5.5),
    ("right_hand_middle_2", "right_hand_middle_3", "r_middle2", "r_middle3", 6.0),
    ("right_hand_middle_3", "right_hand_middle_4", "r_middle3", "r_middle_null", 6.0),
    ("right_hand_ring_1", "right_hand_ring_2", "r_ring1", "r_ring2", 5.5),
    ("right_hand_ring_2", "right_hand_ring_3", "r_ring2", "r_ring3", 6.0),
    ("right_hand_ring_3", "right_hand_ring_4", "r_ring3", "r_ring_null", 6.0),
    ("right_hand_pinky_1", "right_hand_pinky_2", "r_pinky1", "r_pinky2", 5.5),
    ("right_hand_pinky_2", "right_hand_pinky_3", "r_pinky2", "r_pinky3", 6.0),
    ("right_hand_pinky_3", "right_hand_pinky_4", "r_pinky3", "r_pinky_null", 6.0),
    ("left_hand_thumb_1", "left_hand_thumb_2", "l_thumb0", "l_thumb2", 5.0),
    ("left_hand_thumb_2", "left_hand_thumb_3", "l_thumb2", "l_thumb3", 6.0),
    ("left_hand_thumb_3", "left_hand_thumb_4", "l_thumb3", "l_thumb_null", 6.0),
    ("left_hand_index_1", "left_hand_index_2", "l_index1", "l_index2", 5.5),
    ("left_hand_index_2", "left_hand_index_3", "l_index2", "l_index3", 6.0),
    ("left_hand_index_3", "left_hand_index_4", "l_index3", "l_index_null", 6.0),
    ("left_hand_middle_1", "left_hand_middle_2", "l_middle1", "l_middle2", 5.5),
    ("left_hand_middle_2", "left_hand_middle_3", "l_middle2", "l_middle3", 6.0),
    ("left_hand_middle_3", "left_hand_middle_4", "l_middle3", "l_middle_null", 6.0),
    ("left_hand_ring_1", "left_hand_ring_2", "l_ring1", "l_ring2", 5.5),
    ("left_hand_ring_2", "left_hand_ring_3", "l_ring2", "l_ring3", 6.0),
    ("left_hand_ring_3", "left_hand_ring_4", "l_ring3", "l_ring_null", 6.0),
    ("left_hand_pinky_1", "left_hand_pinky_2", "l_pinky1", "l_pinky2", 5.5),
    ("left_hand_pinky_2", "left_hand_pinky_3", "l_pinky2", "l_pinky3", 6.0),
    ("left_hand_pinky_3", "left_hand_pinky_4", "l_pinky3", "l_pinky_null", 6.0),
]

# Semantic body parts (23 clean non-overlapping anatomical regions!)
PART_DEFS: list[tuple[str, list[str], list[str], float]] = [
    # (part_name, gnm_joint_keywords, mhr_joint_keywords, loss_weight)
    ("torso", ["hips", "spine_", "neck", "shoulder"], ["root", "c_spine", "c_neck", "clavicle"], 1.3),
    ("r_uparm", ["right_arm"], ["r_uparm"], 1.1),
    ("r_forearm", ["right_elbow"], ["r_lowarm", "r_wrist_twist"], 1.4),
    ("l_uparm", ["left_arm"], ["l_uparm"], 1.1),
    ("l_forearm", ["left_elbow"], ["l_lowarm", "l_wrist_twist"], 1.4),
    ("r_palm", ["right_hand_exact"], ["r_wrist_exact", "r_pinky0"], 2.8),
    ("l_palm", ["left_hand_exact"], ["l_wrist_exact", "l_pinky0"], 2.8),
    ("r_thumb", ["right_hand_thumb"], ["r_thumb"], 4.5),
    ("r_index", ["right_hand_index"], ["r_index"], 4.5),
    ("r_middle", ["right_hand_middle"], ["r_middle"], 4.5),
    ("r_ring", ["right_hand_ring"], ["r_ring"], 4.5),
    ("r_pinky", ["right_hand_pinky"], ["r_pinky1", "r_pinky2", "r_pinky3", "r_pinky_null"], 4.5),
    ("l_thumb", ["left_hand_thumb"], ["l_thumb"], 4.5),
    ("l_index", ["left_hand_index"], ["l_index"], 4.5),
    ("l_middle", ["left_hand_middle"], ["l_middle"], 4.5),
    ("l_ring", ["left_hand_ring"], ["l_ring"], 4.5),
    ("l_pinky", ["left_hand_pinky"], ["l_pinky1", "l_pinky2", "l_pinky3", "l_pinky_null"], 4.5),
    ("r_thigh", ["right_leg"], ["r_upleg"], 1.1),
    ("r_calf", ["right_knee"], ["r_lowleg"], 1.2),
    ("r_foot", ["right_foot", "right_toe"], ["r_foot", "r_talo", "r_subtalar", "r_transverse", "r_ball"], 2.2),
    ("l_thigh", ["left_leg"], ["l_upleg"], 1.1),
    ("l_calf", ["left_knee"], ["l_lowleg"], 1.2),
    ("l_foot", ["left_foot", "left_toe"], ["l_foot", "l_talo", "l_subtalar", "l_transverse", "l_ball"], 2.2),
]

BODY_CTRL_JOINTS: list[str] = [
    "hips", "spine_1", "spine_2", "spine_3", "neck", "head",
    "right_shoulder", "right_arm", "right_elbow", "right_hand",
    "left_shoulder", "left_arm", "left_elbow", "left_hand",
    "right_leg", "right_knee", "right_foot", "right_toe_base",
    "left_leg", "left_knee", "left_foot", "left_toe_base",
]

R_FINGER_CTRL_JOINTS: list[str] = [
    "right_hand_thumb_1", "right_hand_thumb_2", "right_hand_thumb_3",
    "right_hand_index_1", "right_hand_index_2", "right_hand_index_3",
    "right_hand_middle_1", "right_hand_middle_2", "right_hand_middle_3",
    "right_hand_ring_1", "right_hand_ring_2", "right_hand_ring_3",
    "right_hand_pinky_1", "right_hand_pinky_2", "right_hand_pinky_3",
]

L_FINGER_CTRL_JOINTS: list[str] = [
    "left_hand_thumb_1", "left_hand_thumb_2", "left_hand_thumb_3",
    "left_hand_index_1", "left_hand_index_2", "left_hand_index_3",
    "left_hand_middle_1", "left_hand_middle_2", "left_hand_middle_3",
    "left_hand_ring_1", "left_hand_ring_2", "left_hand_ring_3",
    "left_hand_pinky_1", "left_hand_pinky_2", "left_hand_pinky_3",
]

MHR_BODY_FEAT_JOINTS: list[str] = [
    "root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck", "c_head",
    "r_clavicle", "r_uparm", "r_lowarm", "r_wrist",
    "l_clavicle", "l_uparm", "l_lowarm", "l_wrist",
    "r_upleg", "r_lowleg", "r_foot", "r_ball",
    "l_upleg", "l_lowleg", "l_foot", "l_ball",
]

MHR_RHAND_JOINTS: list[str] = [
    "r_wrist",
    "r_thumb0", "r_thumb1", "r_thumb2", "r_thumb3", "r_thumb_null",
    "r_index1", "r_index2", "r_index3", "r_index_null",
    "r_middle1", "r_middle2", "r_middle3", "r_middle_null",
    "r_ring1", "r_ring2", "r_ring3", "r_ring_null",
    "r_pinky0", "r_pinky1", "r_pinky2", "r_pinky3", "r_pinky_null",
]

MHR_LHAND_JOINTS: list[str] = [n.replace("r_", "l_", 1) for n in MHR_RHAND_JOINTS]


DEFAULT_MHR_JOINT_NAMES: list[str] = [
    "body_world", "root", "l_upleg", "l_lowleg", "l_foot", "l_talocrural", "l_subtalar",
    "l_transversetarsal", "l_ball", "l_lowleg_twist1_proc", "l_lowleg_twist2_proc",
    "l_lowleg_twist3_proc", "l_lowleg_twist4_proc", "l_upleg_twist0_proc", "l_upleg_twist1_proc",
    "l_upleg_twist2_proc", "l_upleg_twist3_proc", "l_upleg_twist4_proc", "r_upleg", "r_lowleg",
    "r_foot", "r_talocrural", "r_subtalar", "r_transversetarsal", "r_ball", "r_lowleg_twist1_proc",
    "r_lowleg_twist2_proc", "r_lowleg_twist3_proc", "r_lowleg_twist4_proc", "r_upleg_twist0_proc",
    "r_upleg_twist1_proc", "r_upleg_twist2_proc", "r_upleg_twist3_proc", "r_upleg_twist4_proc",
    "c_spine0", "c_spine1", "c_spine2", "c_spine3", "r_clavicle", "r_uparm", "r_lowarm",
    "r_wrist_twist", "r_wrist", "r_pinky0", "r_pinky1", "r_pinky2", "r_pinky3", "r_pinky_null",
    "r_ring1", "r_ring2", "r_ring3", "r_ring_null", "r_middle1", "r_middle2", "r_middle3",
    "r_middle_null", "r_index1", "r_index2", "r_index3", "r_index_null", "r_thumb0", "r_thumb1",
    "r_thumb2", "r_thumb3", "r_thumb_null", "r_lowarm_twist1_proc", "r_lowarm_twist2_proc",
    "r_lowarm_twist3_proc", "r_lowarm_twist4_proc", "r_uparm_twist0_proc", "r_uparm_twist1_proc",
    "r_uparm_twist2_proc", "r_uparm_twist3_proc", "r_uparm_twist4_proc", "l_clavicle", "l_uparm",
    "l_lowarm", "l_wrist_twist", "l_wrist", "l_pinky0", "l_pinky1", "l_pinky2", "l_pinky3",
    "l_pinky_null", "l_ring1", "l_ring2", "l_ring3", "l_ring_null", "l_middle1", "l_middle2",
    "l_middle3", "l_middle_null", "l_index1", "l_index2", "l_index3", "l_index_null", "l_thumb0",
    "l_thumb1", "l_thumb2", "l_thumb3", "l_thumb_null", "l_lowarm_twist1_proc",
    "l_lowarm_twist2_proc", "l_lowarm_twist3_proc", "l_lowarm_twist4_proc", "l_uparm_twist0_proc",
    "l_uparm_twist1_proc", "l_uparm_twist2_proc", "l_uparm_twist3_proc", "l_uparm_twist4_proc",
    "c_neck", "c_neck_twist1_proc", "c_neck_twist0_proc", "c_head", "c_jaw", "c_teeth",
    "c_jaw_null", "c_tongue0", "c_tongue1", "c_tongue2", "c_tongue3", "c_tongue4", "r_eye",
    "r_eye_null", "l_eye", "l_eye_null", "c_head_null",
]


def get_mhr_joint_names(mhr_rig) -> list[str]:
    char = mhr_rig.character_torch
    if hasattr(char, "skeleton") and hasattr(char.skeleton, "joint_names"):
        return [str(x) for x in char.skeleton.joint_names]
    return list(DEFAULT_MHR_JOINT_NAMES)


def get_mhr_skinning_weights(mhr_rig, num_joints: int) -> np.ndarray:
    lbs = mhr_rig.character_torch.linear_blend_skinning
    v_idx = lbs.vert_indices_flattened.detach().cpu().numpy()
    j_idx = lbs.skin_indices_flattened.detach().cpu().numpy()
    w_val = lbs.skin_weights_flattened.detach().cpu().numpy()
    V = int(v_idx.max()) + 1
    W = np.zeros((V, num_joints), dtype=np.float32)
    np.add.at(W, (v_idx, j_idx), w_val)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    return W


def _match_joint_keywords(names: list[str], keywords: list[str]) -> list[int]:
    out = []
    for i, n in enumerate(names):
        for kw in keywords:
            if kw.endswith("_exact"):
                if n == kw[:-6]:
                    out.append(i)
                    break
            elif kw in n:
                out.append(i)
                break
    return out


def assign_vertex_parts(weights: np.ndarray, joint_names: list[str], is_mhr: bool) -> np.ndarray:
    """Assign each vertex to its highest-weight anatomical part index in [0..len(PART_DEFS)-1]."""
    P = len(PART_DEFS)
    scores = np.zeros((weights.shape[0], P), dtype=np.float32)
    for pi, (_, g_kw, m_kw, _) in enumerate(PART_DEFS):
        j_ids = _match_joint_keywords(joint_names, m_kw if is_mhr else g_kw)
        if j_ids:
            scores[:, pi] = weights[:, j_ids].sum(axis=1)
    return np.argmax(scores, axis=1).astype(np.int32)


def closest_points_on_triangles_np(points: np.ndarray, tri_v0: np.ndarray, tri_v1: np.ndarray, tri_v2: np.ndarray, k_cands: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest point on mesh triangles using cKDTree over centroids + exact Ericson projection."""
    centroids = (tri_v0 + tri_v1 + tri_v2) / 3.0
    k = min(k_cands, len(centroids))
    _, cand_f = cKDTree(centroids).query(points, k=k)
    if k == 1:
        cand_f = cand_f[:, None]

    N = len(points)
    P = points[:, None, :]  # (N, 1, 3)
    A = tri_v0[cand_f]      # (N, k, 3)
    B = tri_v1[cand_f]
    C = tri_v2[cand_f]

    AB = B - A
    AC = C - A
    AP = P - A

    d1 = np.einsum("nki,nki->nk", AB, AP)
    d2 = np.einsum("nki,nki->nk", AC, AP)
    BP = P - B
    d3 = np.einsum("nki,nki->nk", AB, BP)
    d4 = np.einsum("nki,nki->nk", AC, BP)
    CP = P - C
    d5 = np.einsum("nki,nki->nk", AB, CP)
    d6 = np.einsum("nki,nki->nk", AC, CP)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior barycentrics
    denom = 1.0 / np.maximum(va + vb + vc, 1e-12)
    v_b = vb * denom
    w_b = vc * denom
    u_b = 1.0 - v_b - w_b

    # Voronoi regions
    rA = (d1 <= 0.0) & (d2 <= 0.0)
    rB = (d3 >= 0.0) & (d4 <= d3)
    rC = (d6 >= 0.0) & (d5 <= d6)
    rAB = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    rAC = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    rBC = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)

    tAB = np.clip(d1 / np.maximum(d1 - d3, 1e-12), 0.0, 1.0)
    tAC = np.clip(d2 / np.maximum(d2 - d6, 1e-12), 0.0, 1.0)
    tBC = np.clip((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-12), 0.0, 1.0)

    # Apply edge then vertex regions
    u_b = np.where(rAB, 1.0 - tAB, u_b); v_b = np.where(rAB, tAB, v_b); w_b = np.where(rAB, 0.0, w_b)
    u_b = np.where(rAC, 1.0 - tAC, u_b); v_b = np.where(rAC, 0.0, v_b); w_b = np.where(rAC, tAC, w_b)
    u_b = np.where(rBC, 0.0, u_b); v_b = np.where(rBC, 1.0 - tBC, v_b); w_b = np.where(rBC, tBC, w_b)

    u_b = np.where(rA, 1.0, u_b); v_b = np.where(rA, 0.0, v_b); w_b = np.where(rA, 0.0, w_b)
    u_b = np.where(rB, 0.0, u_b); v_b = np.where(rB, 1.0, v_b); w_b = np.where(rB, 0.0, w_b)
    u_b = np.where(rC, 0.0, u_b); v_b = np.where(rC, 0.0, v_b); w_b = np.where(rC, 1.0, w_b)

    proj = u_b[..., None] * A + v_b[..., None] * B + w_b[..., None] * C
    d2_all = np.sum((P - proj) ** 2, axis=-1)
    best_j = np.argmin(d2_all, axis=1)
    row = np.arange(N)
    best_f = cand_f[row, best_j]
    best_bary = np.stack([u_b[row, best_j], v_b[row, best_j], w_b[row, best_j]], axis=-1).astype(np.float32)
    best_dist = np.sqrt(np.maximum(d2_all[row, best_j], 0.0)).astype(np.float32)
    return best_f.astype(np.int64), best_bary, best_dist


def extract_mhr_identity_features(
    shape_45: torch.Tensor,
    scale_74: torch.Tensor,
    j_rest: torch.Tensor,
    mhr_j_idx_dict: dict[str, int],
) -> torch.Tensor:
    """Pose-invariant MHR identity features: shape_45 + scale_74 + canonical bone lengths & ratios."""
    def dist(a: str, b: str) -> torch.Tensor:
        return torch.norm(j_rest[:, mhr_j_idx_dict[b]] - j_rest[:, mhr_j_idx_dict[a]], dim=-1, keepdim=True)

    pairs = [
        ("root", "c_neck"), ("c_neck", "c_head"), ("r_uparm", "l_uparm"), ("r_upleg", "l_upleg"),
        ("r_uparm", "r_lowarm"), ("r_lowarm", "r_wrist"), ("l_uparm", "l_lowarm"), ("l_lowarm", "l_wrist"),
        ("r_upleg", "r_lowleg"), ("r_lowleg", "r_foot"), ("r_foot", "r_ball"),
        ("l_upleg", "l_lowleg"), ("l_lowleg", "l_foot"), ("l_foot", "l_ball"),
        ("r_wrist", "r_index1"), ("r_wrist", "r_middle1"), ("r_wrist", "r_pinky1"), ("r_index1", "r_pinky1"),
        ("l_wrist", "l_index1"), ("l_wrist", "l_middle1"), ("l_wrist", "l_pinky1"), ("l_index1", "l_pinky1"),
        ("r_thumb0", "r_thumb2"), ("r_thumb2", "r_thumb3"), ("r_thumb3", "r_thumb_null"),
        ("r_index1", "r_index2"), ("r_index2", "r_index3"), ("r_index3", "r_index_null"),
        ("r_middle1", "r_middle2"), ("r_middle2", "r_middle3"), ("r_middle3", "r_middle_null"),
        ("r_ring1", "r_ring2"), ("r_ring2", "r_ring3"), ("r_ring3", "r_ring_null"),
        ("r_pinky1", "r_pinky2"), ("r_pinky2", "r_pinky3"), ("r_pinky3", "r_pinky_null"),
        ("l_thumb0", "l_thumb2"), ("l_thumb2", "l_thumb3"), ("l_thumb3", "l_thumb_null"),
        ("l_index1", "l_index2"), ("l_index2", "l_index3"), ("l_index3", "l_index_null"),
        ("l_middle1", "l_middle2"), ("l_middle2", "l_middle3"), ("l_middle3", "l_middle_null"),
        ("l_ring1", "l_ring2"), ("l_ring2", "l_ring3"), ("l_ring3", "l_ring_null"),
        ("l_pinky1", "l_pinky2"), ("l_pinky2", "l_pinky3"), ("l_pinky3", "l_pinky_null"),
    ]
    lens = torch.cat([dist(a, b) for a, b in pairs], dim=-1)  # (B, 52)
    # Normalize lengths around 0.2m scale
    lens_norm = (lens - 0.15) * 4.0
    return torch.cat([shape_45, scale_74, lens_norm], dim=-1)  # (B, 171)


# =============================================================================
# 3. Neural Models: Separate Identity Network & Separate Pose+Digit Network
# =============================================================================

class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MHR2GNMIdentityNet(nn.Module):
    """Pure Identity Transfer: MHR (shape_45, scale_74, rest bone lengths) -> GNM (z_skel, id_body, id_hand)."""
    def __init__(self, in_dim: int = 171, hidden: int = 512, n_blocks: int = 6,
                 skel_dim: int = 61, body_dim: int = 100, hand_dim: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResMLPBlock(hidden) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head_skel = nn.Sequential(nn.Linear(hidden, 256), nn.SiLU(), nn.Linear(256, skel_dim))
        self.head_body = nn.Sequential(nn.Linear(hidden, 256), nn.SiLU(), nn.Linear(256, body_dim))
        self.head_hand = nn.Sequential(nn.Linear(hidden, 128), nn.SiLU(), nn.Linear(128, hand_dim))
        # Initialize output heads near 0 so initial prediction is exact clean GNM template!
        for hd in (self.head_skel, self.head_body, self.head_hand):
            nn.init.zeros_(hd[-1].weight)
            nn.init.zeros_(hd[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = F.silu(self.norm(h))
        z_skel = self.head_skel(h)
        id_body = self.head_body(h)
        id_hand = self.head_hand(h)
        return z_skel, id_body, id_hand


class HandDigitPoseHead(nn.Module):
    """Wrist-local Pose+Digit sub-network (100% invariant to world arm pose & scale!)."""
    def __init__(self, in_dim: int, hidden: int = 384, n_blocks: int = 5, n_joints: int = 15):
        super().__init__()
        self.n_joints = n_joints
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResMLPBlock(hidden) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_joints * 6)
        # Initialize near identity 6D rotation [1,0,0, 0,1,0]
        nn.init.zeros_(self.head.weight)
        init_6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat(n_joints)
        self.head.bias.data.copy_(init_6d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = F.silu(self.norm(h))
        r6 = self.head(h).view(-1, self.n_joints, 6)
        R = rot6d_to_rotmat(r6)
        return rotmat_to_axis_angle(R)


class MHR2GNMPoseNet(nn.Module):
    """Pure Pose + All-30-Digit Transfer: MHR pose + posed skeleton -> GNM (64, 3) rotations + (3,) translation."""
    def __init__(
        self,
        body_in_dim: int,
        hand_in_dim: int,
        gb_joint_names: list[str],
        hidden_body: int = 512,
        hidden_hand: int = 384,
    ):
        super().__init__()
        self.num_joints = len(gb_joint_names)
        self.body_idx = [gb_joint_names.index(n) for n in BODY_CTRL_JOINTS]
        self.r_finger_idx = [gb_joint_names.index(n) for n in R_FINGER_CTRL_JOINTS]
        self.l_finger_idx = [gb_joint_names.index(n) for n in L_FINGER_CTRL_JOINTS]
        self.register_buffer("body_idx_t", torch.tensor(self.body_idx, dtype=torch.long))
        self.register_buffer("r_finger_idx_t", torch.tensor(self.r_finger_idx, dtype=torch.long))
        self.register_buffer("l_finger_idx_t", torch.tensor(self.l_finger_idx, dtype=torch.long))

        # Body trunk + limbs + wrists + global root translation residual
        self.body_in = nn.Linear(body_in_dim, hidden_body)
        self.body_blocks = nn.ModuleList([ResMLPBlock(hidden_body) for _ in range(6)])
        self.body_norm = nn.LayerNorm(hidden_body)
        self.body_rot_head = nn.Linear(hidden_body, len(self.body_idx) * 6)
        self.body_tr_head = nn.Linear(hidden_body, 3)
        nn.init.zeros_(self.body_rot_head.weight)
        init_b6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat(len(self.body_idx))
        self.body_rot_head.bias.data.copy_(init_b6)
        nn.init.zeros_(self.body_tr_head.weight)
        nn.init.zeros_(self.body_tr_head.bias)

        # Dedicated wrist-local Left & Right Hand+Digit networks (15 joints each!)
        self.r_hand_net = HandDigitPoseHead(hand_in_dim, hidden=hidden_hand, n_blocks=5, n_joints=len(self.r_finger_idx))
        self.l_hand_net = HandDigitPoseHead(hand_in_dim, hidden=hidden_hand, n_blocks=5, n_joints=len(self.l_finger_idx))

    def forward(
        self,
        body_feat: torch.Tensor,
        r_hand_feat: torch.Tensor,
        l_hand_feat: torch.Tensor,
        root_tr_base: torch.Tensor,
        R_glob: torch.Tensor,
        bo0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = body_feat.shape[0]
        h = self.body_in(body_feat)
        for blk in self.body_blocks:
            h = blk(h)
        h = F.silu(self.body_norm(h))
        b_r6 = self.body_rot_head(h).view(B, len(self.body_idx), 6)
        b_R = rot6d_to_rotmat(b_r6)
        # Exact SO(3)-equivariant global root composition: R_hips_world = R_glob @ R_hips_delta!
        R_hips_world = torch.einsum("bij,bjk->bik", R_glob, b_R[:, 0])
        aa_hips_world = rotmat_to_axis_angle(R_hips_world)
        aa_hips_local = torch.einsum("mn,bm->bn", bo0, aa_hips_world)  # bo0^T @ aa_world

        b_aa = rotmat_to_axis_angle(b_R)
        b_aa = torch.cat([aa_hips_local.unsqueeze(1), b_aa[:, 1:]], dim=1)
        # Rotate root translation residual by R_glob so translation residual is also SO(3)-equivariant!
        tr_delta_w = torch.einsum("bij,bj->bi", R_glob, self.body_tr_head(h) * 0.15)
        tr = root_tr_base + tr_delta_w

        r_aa = self.r_hand_net(r_hand_feat)
        l_aa = self.l_hand_net(l_hand_feat)

        rots = body_feat.new_zeros((B, self.num_joints, 3))
        rots[:, self.body_idx_t, :] = b_aa
        rots[:, self.r_finger_idx_t, :] = r_aa
        rots[:, self.l_finger_idx_t, :] = l_aa
        return rots, tr


def build_pose_features(
    mhr_params_pose130: torch.Tensor,
    mhr_sk: torch.Tensor,
    z_skel: torch.Tensor,
    mhr_j_idx_dict: dict[str, int],
    R_mhr_root_rest: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 100% SO(3)-equivariant root-local body features + wrist-local hand features!

    mhr_params_pose130: (B, 130)
    mhr_sk: (B, 127, 8) [pos_cm(3), quat_xyzw(4), scale(1)] in MHR rig space
    """
    B = mhr_sk.shape[0]
    j_pos = mhr_sk[:, :, :3] * 0.01  # meters
    j_quat = mhr_sk[:, :, 3:7]       # xyzw
    j_R = quat_xyzw_to_rotmat(j_quat)  # (B, 127, 3, 3)

    # 1. Exact global root rotation delta from MHR rest pose: R_glob = R_root @ R_root_rest^T
    root_i = mhr_j_idx_dict["root"]
    R_root = j_R[:, root_i]  # (B, 3, 3)
    R_glob = torch.einsum("bij,kj->bik", R_root, R_mhr_root_rest)  # R_root @ R_rest^T
    R_glob_T = R_glob.transpose(-1, -2)

    # Transform ALL body joints & orientations into ROOT-LOCAL frame (100% invariant to 360deg yaw/pitch/roll!)
    root_p = j_pos[:, root_i:root_i + 1, :]
    body_j_ids = [mhr_j_idx_dict[n] for n in MHR_BODY_FEAT_JOINTS]
    body_rel_loc = torch.einsum("bij,bnj->bni", R_glob_T, j_pos[:, body_j_ids, :] - root_p).reshape(B, -1)  # 23*3 = 69
    orient_j = [mhr_j_idx_dict[n] for n in [
        "root", "c_spine3", "c_neck", "c_head",
        "r_uparm", "r_lowarm", "r_wrist", "l_uparm", "l_lowarm", "l_wrist",
        "r_upleg", "r_lowleg", "r_foot", "l_upleg", "l_lowleg", "l_foot",
    ]]
    body_R_loc = torch.einsum("bij,bnjk->bnik", R_glob_T, j_R[:, orient_j])
    body_rot6d = body_R_loc[..., :2].reshape(B, -1)  # 16*6 = 96
    # Internal MHR body pose params ONLY (exclude global root [0:6]!): [6:68] (62) + [122:130] (8) = 70
    p_body = torch.cat([mhr_params_pose130[:, 6:68], mhr_params_pose130[:, 122:130]], dim=-1)  # 70
    body_feat = torch.cat([p_body, body_rel_loc, body_rot6d, z_skel], dim=-1)  # 70 + 69 + 96 + 61 = 296

    # 2. Wrist-local hand features (100% invariant to arm pose, world orientation & hand scale!)
    def _hand_feats(hand_names: list[str], p_slice: torch.Tensor) -> torch.Tensor:
        h_ids = [mhr_j_idx_dict[n] for n in hand_names]
        w_id = h_ids[0]
        R_w = j_R[:, w_id]  # (B, 3, 3)
        p_w = j_pos[:, w_id:w_id + 1, :]
        rel_w = torch.einsum("bij,bnj->bni", R_w.transpose(-1, -2), j_pos[:, h_ids, :] - p_w)
        mid1_local = rel_w[:, hand_names.index(hand_names[0][0] + "_middle1"), :]
        palm_len = torch.norm(mid1_local, dim=-1, keepdim=True).clamp(min=0.04)
        rel_norm = (rel_w[:, 1:, :] / palm_len.unsqueeze(-1)).reshape(B, -1)  # 22*3 = 66
        bone_pairs = [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),      # thumb
            (0, 6), (6, 7), (7, 8), (8, 9),              # index
            (0, 10), (10, 11), (11, 12), (12, 13),       # middle
            (0, 14), (14, 15), (15, 16), (16, 17),       # ring
            (0, 19), (19, 20), (20, 21), (21, 22),       # pinky
        ]
        dirs = [F.normalize(rel_w[:, b] - rel_w[:, a], dim=-1, eps=1e-6) for a, b in bone_pairs]
        dirs_cat = torch.cat(dirs, dim=-1)  # 21*3 = 63
        f_orient_ids = [h_ids[i] for i in [1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 19, 20, 21]]
        R_loc = torch.einsum("bij,bnjk->bnik", R_w.transpose(-1, -2), j_R[:, f_orient_ids])
        f_r6 = R_loc[..., :2].reshape(B, -1)  # 16*6 = 96
        return torch.cat([p_slice, rel_norm, dirs_cat, f_r6], dim=-1)  # 27 + 66 + 63 + 96 = 252

    r_hand_feat = _hand_feats(MHR_RHAND_JOINTS, mhr_params_pose130[:, 68:95])
    l_hand_feat = _hand_feats(MHR_LHAND_JOINTS, mhr_params_pose130[:, 95:122])
    return body_feat, r_hand_feat, l_hand_feat, R_glob


# =============================================================================
# 4. Shared Loss Helpers (Dense Barycentric + Joints + Bones + Biomechanics!)
# =============================================================================

class CorrespondenceHelper(nn.Module):
    def __init__(self, corr_npz: Path, gb: GNMBodyV4Torch, mhr_jnames: list[str], device: torch.device):
        super().__init__()
        c = np.load(corr_npz, allow_pickle=False)
        self.register_buffer("mhr_apose_130", torch.from_numpy(c["mhr_apose_130"].astype(np.float32)).to(device))
        self.register_buffer("gnm_v_idx", torch.from_numpy(c["gnm_v_idx"].astype(np.int64)).to(device))
        self.register_buffer("mhr_tri_v", torch.from_numpy(c["mhr_tri_v"].astype(np.int64)).to(device))  # (N, 3)
        self.register_buffer("bary_w", torch.from_numpy(c["bary_w"].astype(np.float32)).to(device))       # (N, 3)
        self.register_buffer("v_weight", torch.from_numpy(c["v_weight"].astype(np.float32)).to(device))   # (N,)
        self.register_buffer("part_id", torch.from_numpy(c["part_id"].astype(np.int64)).to(device))       # (N,)

        part_names = [p[0] for p in PART_DEFS]
        r_hand_pids = [part_names.index(k) for k in ("r_palm", "r_thumb", "r_index", "r_middle", "r_ring", "r_pinky")]
        l_hand_pids = [part_names.index(k) for k in ("l_palm", "l_thumb", "l_index", "l_middle", "l_ring", "l_pinky")]
        digit_pids = [part_names.index(k) for k in (
            "r_thumb", "r_index", "r_middle", "r_ring", "r_pinky",
            "l_thumb", "l_index", "l_middle", "l_ring", "l_pinky",
        )]
        pid_np = c["part_id"].astype(np.int64)
        self.register_buffer("is_r_hand_corr", torch.from_numpy(np.isin(pid_np, r_hand_pids)).to(device))
        self.register_buffer("is_l_hand_corr", torch.from_numpy(np.isin(pid_np, l_hand_pids)).to(device))
        self.register_buffer("is_digit_corr", torch.from_numpy(np.isin(pid_np, digit_pids)).to(device))
        self.register_buffer("is_body_corr", torch.from_numpy(~np.isin(pid_np, r_hand_pids + l_hand_pids)).to(device))

        # Joint & bone-dir index tensors
        g_pos, m_pos, w_pos = [], [], []
        for gn, mn, w in JOINT_POS_MAP:
            g_pos.append(gb.joint_names.index(gn))
            m_pos.append(mhr_jnames.index(mn))
            w_pos.append(w)
        self.register_buffer("g_pos_idx", torch.tensor(g_pos, dtype=torch.long, device=device))
        self.register_buffer("m_pos_idx", torch.tensor(m_pos, dtype=torch.long, device=device))
        self.register_buffer("w_pos", torch.tensor(w_pos, dtype=torch.float32, device=device))

        ga, gb_i, ma, mb, wb = [], [], [], [], []
        for g1, g2, m1, m2, w in BONE_DIR_MAP:
            ga.append(gb.joint_names.index(g1)); gb_i.append(gb.joint_names.index(g2))
            ma.append(mhr_jnames.index(m1)); mb.append(mhr_jnames.index(m2))
            wb.append(w)
        self.register_buffer("ga_idx", torch.tensor(ga, dtype=torch.long, device=device))
        self.register_buffer("gb_idx", torch.tensor(gb_i, dtype=torch.long, device=device))
        self.register_buffer("ma_idx", torch.tensor(ma, dtype=torch.long, device=device))
        self.register_buffer("mb_idx", torch.tensor(mb, dtype=torch.long, device=device))
        self.register_buffer("w_bone", torch.tensor(wb, dtype=torch.float32, device=device))

        # Biomechanical joint index groups
        self.neck_j = gb.joint_names.index("neck")
        self.head_j = gb.joint_names.index("head")
        self.sp1_j = gb.joint_names.index("spine_1")
        self.sp2_j = gb.joint_names.index("spine_2")
        self.sp3_j = gb.joint_names.index("spine_3")
        self.r_wrist_g = gb.joint_names.index("right_hand")
        self.l_wrist_g = gb.joint_names.index("left_hand")
        self.r_wrist_m = mhr_jnames.index("r_wrist")
        self.l_wrist_m = mhr_jnames.index("l_wrist")

        f_all = [gb.joint_names.index(n) for n in R_FINGER_CTRL_JOINTS + L_FINGER_CTRL_JOINTS]
        f_pip_dip = [
            gb.joint_names.index(n) for n in R_FINGER_CTRL_JOINTS + L_FINGER_CTRL_JOINTS
            if ("thumb" not in n) and (n.endswith("_2") or n.endswith("_3"))
        ]
        self.register_buffer("finger_all_j", torch.tensor(f_all, dtype=torch.long, device=device))
        self.register_buffer("finger_pip_dip_j", torch.tensor(f_pip_dip, dtype=torch.long, device=device))
        self.register_buffer("elbow_knee_j", torch.tensor([
            gb.joint_names.index(n) for n in ("right_elbow", "left_elbow", "right_knee", "left_knee")
        ], dtype=torch.long, device=device))

    def map_mhr_verts(self, v_mhr: torch.Tensor) -> torch.Tensor:
        """v_mhr: (B, 18439, 3) -> exact dense target points (B, N_corr, 3) on GNM exterior body+hands+feet."""
        v0 = v_mhr[:, self.mhr_tri_v[:, 0], :]
        v1 = v_mhr[:, self.mhr_tri_v[:, 1], :]
        v2 = v_mhr[:, self.mhr_tri_v[:, 2], :]
        bw = self.bary_w.unsqueeze(0)  # (1, N, 3)
        return bw[..., 0:1] * v0 + bw[..., 1:2] * v1 + bw[..., 2:3] * v2

    def biomech_pose_loss(self, rots: torch.Tensor) -> torch.Tensor:
        """Clean biomechanical prior: ZERO neck counter-twist, ZERO finger bone-axis twist!"""
        # 1. Neck & head: penalize excessive neck axial twist (local Z) and opposite-sign counter-twist!
        r_neck = rots[:, self.neck_j, :]
        r_head = rots[:, self.head_j, :]
        l_neck_tw = torch.mean(r_neck[:, 2] ** 2) * 1.5
        l_neck_counter = torch.mean(F.relu(-(r_neck * r_head))) * 2.5
        l_neck_mag = torch.mean(F.relu(torch.norm(r_neck, dim=-1) - 0.55) ** 2) * 2.0
        # Smooth spine sharing + HARD anti-windup (prevents 360deg torso corkscrew forever!)
        r_sp = rots[:, [self.sp1_j, self.sp2_j, self.sp3_j], :]
        l_spine = (
            torch.mean((rots[:, self.sp1_j] - rots[:, self.sp2_j]) ** 2)
            + torch.mean((rots[:, self.sp2_j] - rots[:, self.sp3_j]) ** 2)
        ) * 0.45 + torch.mean(r_sp ** 2) * 0.35 + torch.mean(F.relu(r_sp.abs() - 0.55) ** 2) * 8.0
        # 2. Finger bone-axis twist (local Z = index 2 in bone_aligned frame!) -> ZERO sausage twist!
        r_f = rots[:, self.finger_all_j, :]
        l_f_twist = torch.mean(r_f[..., 2] ** 2) * 3.5
        # PIP/DIP gentle off-hinge regularization (local X = splay/lateral bend, keep clean hinge!)
        r_pd = rots[:, self.finger_pip_dip_j, :]
        l_f_hinge = torch.mean(r_pd[..., 0] ** 2) * 0.45 + torch.mean(r_pd[..., 2] ** 2) * 4.0
        # 3. Elbow & knee axial twist (local Z) -> clean hinge! (forearm pronation lives in wrist twist driver!)
        r_ek = rots[:, self.elbow_knee_j, :]
        l_ek_twist = torch.mean(r_ek[..., 2] ** 2) * 1.2
        # Mild shortest-angle geodesic regularization on all internal joints
        l_geo = torch.mean(rots[:, 1:, :] ** 2) * 0.015
        return l_neck_tw + l_neck_counter + l_neck_mag + l_spine + l_f_twist + l_f_hinge + l_ek_twist + l_geo


# =============================================================================
# 5. STEP 1: Build Exact Part-Aware Dense Barycentric Correspondence
# =============================================================================

def cmd_build_correspondence(args: argparse.Namespace) -> None:
    t0 = time.time()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    gb = GNMBodyV4Torch(args.static_npz, device)
    mhr = torch.jit.load(str(args.mhr_pt), map_location=device)
    mhr.eval()
    mhr_jnames = get_mhr_joint_names(mhr)
    mhr_faces = mhr.character_torch.mesh.faces.detach().cpu().numpy().astype(np.int64)
    mhr_W = get_mhr_skinning_weights(mhr, len(mhr_jnames))

    # Build joint & bone-dir index tensors
    g_pos = torch.tensor([gb.joint_names.index(g) for g, _, _ in JOINT_POS_MAP], device=device)
    m_pos = torch.tensor([mhr_jnames.index(m) for _, m, _ in JOINT_POS_MAP], device=device)
    w_pos = torch.tensor([w for _, _, w in JOINT_POS_MAP], device=device)
    ga = torch.tensor([gb.joint_names.index(x[0]) for x in BONE_DIR_MAP], device=device)
    gb_i = torch.tensor([gb.joint_names.index(x[1]) for x in BONE_DIR_MAP], device=device)
    ma = torch.tensor([mhr_jnames.index(x[2]) for x in BONE_DIR_MAP], device=device)
    mb = torch.tensor([mhr_jnames.index(x[3]) for x in BONE_DIR_MAP], device=device)
    wb = torch.tensor([x[4] for x in BONE_DIR_MAP], device=device)

    # 1A. Optimize static symmetric MHR pose `mhr_apose_130` so MHR(shape=0, pose, scale=0)
    #     aligns 1-to-1 with GNM Body V4 canonical bind pose (id=0, rot=0)!
    #     We optimize MHR params[0:130] (keeping shape=0 and scale=0!) via finite-diff/autograd!
    gnm_v0 = gb.tmpl_v.detach()  # (37105, 3)
    gnm_j0 = gb.tmpl_j.detach()  # (64, 3)

    mhr_pose_130 = nn.Parameter(torch.zeros((1, 130), device=device, dtype=torch.float32))
    z_shape = torch.zeros((1, 45), device=device)
    z_scale = torch.zeros((1, 74), device=device)
    z_expr = torch.zeros((1, 72), device=device)

    # Also allow small temporary GNM neutral identity delta JUST during template correspondence matching
    # (so MHR template & GNM template overlap within ~1-2mm before closest-triangle projection!)
    z_skel_tmp = nn.Parameter(torch.zeros((1, len(gb.idx_skel)), device=device))
    id_body_tmp = nn.Parameter(torch.zeros((1, len(gb.idx_body)), device=device))
    id_hand_tmp = nn.Parameter(torch.zeros((1, len(gb.idx_hand)), device=device))

    # First lock pure `mhr_pose_130` with GNM id=0 (300 steps)!
    opt_pose = torch.optim.Adam([mhr_pose_130], lr=0.025)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pose, T_max=350, eta_min=0.002)
    g_dir_0 = F.normalize(gnm_j0[gb_i] - gnm_j0[ga], dim=-1, eps=1e-7)

    # Subsample GNM & MHR exterior non-head vertices for coarse Chamfer during pose alignment
    gnm_ext_mask = gb.vg["skin_exterior"] & (~gb.vg["head"])
    gnm_ext_idx = np.where(gnm_ext_mask)[0]
    gnm_parts = assign_vertex_parts(gb.ctrl_weights_np, gb.joint_names, is_mhr=False)
    mhr_head_js = _match_joint_keywords(mhr_jnames, ["c_head", "c_jaw", "c_teeth", "c_tongue", "r_eye", "l_eye"])
    mhr_is_head = mhr_W[:, mhr_head_js].sum(1) > 0.45
    mhr_parts = assign_vertex_parts(mhr_W, mhr_jnames, is_mhr=True)

    rng = np.random.default_rng(42)
    gnm_sub = torch.from_numpy(rng.choice(gnm_ext_idx, size=2400, replace=False)).to(device)
    mhr_body_idx = np.where(~mhr_is_head)[0]
    mhr_sub = torch.from_numpy(rng.choice(mhr_body_idx, size=2400, replace=False)).to(device)

    for it in range(1, 351):
        opt_pose.zero_grad(set_to_none=True)
        full_p = torch.cat([mhr_pose_130, z_scale], dim=-1)
        vm_cm, skm = mhr(z_shape, full_p, z_expr)
        vm = vm_cm[0] * 0.01
        jm = skm[0, :, :3] * 0.01

        l_j = torch.mean(torch.sum((jm[m_pos] - gnm_j0[g_pos]) ** 2, dim=-1) * w_pos) * 180.0
        m_dir = F.normalize(jm[mb] - jm[ma], dim=-1, eps=1e-7)
        l_b = torch.mean((1.0 - torch.sum(m_dir * g_dir_0, dim=-1)) * wb) * 6.0
        d2 = torch.cdist(gnm_v0[gnm_sub], vm[mhr_sub]) ** 2
        l_ch = (d2.min(1).values.mean() + d2.min(0).values.mean()) * 40.0
        l_reg = 0.015 * torch.mean(mhr_pose_130[:, 6:] ** 2)
        (l_j + l_b + l_ch + l_reg).backward()
        opt_pose.step()
        sched_p.step()
        if it in (1, 150, 350):
            j_mm = torch.norm(jm[m_pos] - gnm_j0[g_pos], dim=-1).median().item() * 1000.0
            print(f"  [Corr 1A mhr_apose it {it:3d}] j_med={j_mm:.2f}mm l_j={l_j.item():.4f} l_b={l_b.item():.4f} l_ch={l_ch.item():.4f}", flush=True)

    mhr_apose_frozen = mhr_pose_130.detach().clone()

    # 1B. Now freeze `mhr_apose_frozen`, compute MHR neutral template in GNM A-pose, and briefly fit
    #     temporary smooth GNM identity (z_skel_tmp, id_body_tmp, id_hand_tmp) so template surfaces
    #     overlap tightly for ultra-clean closest-triangle barycentric lookup!
    with torch.no_grad():
        vm_cm, skm = mhr(z_shape, torch.cat([mhr_apose_frozen, z_scale], dim=-1), z_expr)
        vm_rest = vm_cm[0] * 0.01  # (18439, 3)
        jm_rest = skm[0, :, :3] * 0.01

    # Part-wise vertex lists for crisp part-aware Chamfer during 1B
    part_pairs_t = []
    for pi in range(len(PART_DEFS)):
        gi = np.where(gnm_ext_mask & (gnm_parts == pi))[0]
        mi = np.where((~mhr_is_head) & (mhr_parts == pi))[0]
        if len(gi) > 0 and len(mi) > 0:
            gi_s = rng.choice(gi, size=min(400, len(gi)), replace=False)
            mi_s = rng.choice(mi, size=min(400, len(mi)), replace=False)
            part_pairs_t.append((
                torch.from_numpy(gi_s).to(device),
                torch.from_numpy(mi_s).to(device),
                PART_DEFS[pi][3],
            ))

    opt_id = torch.optim.Adam([
        {"params": [z_skel_tmp], "lr": 0.02},
        {"params": [id_body_tmp, id_hand_tmp], "lr": 0.03},
    ])
    gnm_ext_t = torch.from_numpy(gnm_ext_idx).to(device)
    for it in range(1, 221):
        opt_id.zero_grad(set_to_none=True)
        id_v = gb.build_identity_batch(z_skel_tmp, id_body_tmp, id_hand_tmp)
        vg_b, jg_b = gb.bind_pose(id_v)
        vg0, jg0 = vg_b[0], jg_b[0]
        l_ch = vg0.new_tensor(0.0)
        for gi_t, mi_t, pw in part_pairs_t:
            d2 = torch.cdist(vg0[gi_t], vm_rest[mi_t]) ** 2
            l_ch = l_ch + pw * (d2.min(1).values.mean() + d2.min(0).values.mean())
        l_ch = l_ch * 18.0
        l_j = torch.mean(torch.sum((jg0[g_pos] - jm_rest[m_pos]) ** 2, dim=-1) * w_pos) * 140.0
        dv = vg_b - gb.tmpl_v.unsqueeze(0)
        l_lap = gb.laplacian_loss_batch(dv, gnm_ext_t) * 25000.0
        # Bilateral symmetry on temporary template fit
        dv_m = dv[:, gb.mirror_idx, :].clone()
        dv_m[..., 0] = -dv_m[..., 0]
        l_sym = torch.mean((dv[:, gnm_ext_t] - dv_m[:, gnm_ext_t]) ** 2) * 800.0
        l_reg = 0.02 * (z_skel_tmp ** 2).mean() + 0.05 * (id_body_tmp ** 2).mean() + 0.02 * (id_hand_tmp ** 2).mean()
        (l_ch + l_j + l_lap + l_sym + l_reg).backward()
        opt_id.step()

    with torch.no_grad():
        id_v = gb.build_identity_batch(z_skel_tmp, id_body_tmp, id_hand_tmp)
        vg_init_nricp = gb.bind_pose(id_v)[0].detach()  # (1, 37105, 3)

    # 1B-ii. Smooth Laplacian non-rigid registration (STRICTLY for distortion-free barycentric
    #        template correspondence — discarded immediately after closest-triangle lookup!)
    nricp_dv = nn.Parameter(torch.zeros_like(vg_init_nricp))
    opt_nr = torch.optim.Adam([nricp_dv], lr=0.008)
    for it in range(1, 141):
        opt_nr.zero_grad(set_to_none=True)
        vg_nr = vg_init_nricp + nricp_dv
        vg0 = vg_nr[0]
        l_ch = vg0.new_tensor(0.0)
        for gi_t, mi_t, pw in part_pairs_t:
            d2 = torch.cdist(vg0[gi_t], vm_rest[mi_t]) ** 2
            l_ch = l_ch + pw * (d2.min(1).values.mean() + d2.min(0).values.mean())
        l_lap = gb.laplacian_loss_batch(nricp_dv, gnm_ext_t) * 80000.0
        l_mag = torch.mean(nricp_dv[:, gnm_ext_t] ** 2) * 15.0
        (l_ch * 30.0 + l_lap + l_mag).backward()
        opt_nr.step()

    with torch.no_grad():
        vg_aligned = (vg_init_nricp + nricp_dv)[0].cpu().numpy()
        vm_rest_np = vm_rest.cpu().numpy()

    # 1C. Part-aware exact closest-point-on-triangle projection for ALL 19,284 GNM exterior non-head verts!
    # Allow small neighbor-part overlap ONLY at connected anatomical junctions (never across fingers or L/R legs!).
    NEIGHBORS: dict[str, list[str]] = {
        "torso": ["torso", "r_uparm", "l_uparm", "r_thigh", "l_thigh"],
        "r_uparm": ["r_uparm", "torso", "r_forearm"],
        "r_forearm": ["r_forearm", "r_uparm", "r_palm"],
        "l_uparm": ["l_uparm", "torso", "l_forearm"],
        "l_forearm": ["l_forearm", "l_uparm", "l_palm"],
        "r_palm": ["r_palm", "r_forearm", "r_thumb", "r_index", "r_middle", "r_ring", "r_pinky"],
        "l_palm": ["l_palm", "l_forearm", "l_thumb", "l_index", "l_middle", "l_ring", "l_pinky"],
        "r_thumb": ["r_thumb", "r_palm"],
        "r_index": ["r_index", "r_palm"],
        "r_middle": ["r_middle", "r_palm"],
        "r_ring": ["r_ring", "r_palm"],
        "r_pinky": ["r_pinky", "r_palm"],
        "l_thumb": ["l_thumb", "l_palm"],
        "l_index": ["l_index", "l_palm"],
        "l_middle": ["l_middle", "l_palm"],
        "l_ring": ["l_ring", "l_palm"],
        "l_pinky": ["l_pinky", "l_palm"],
        "r_thigh": ["r_thigh", "torso", "r_calf"],
        "r_calf": ["r_calf", "r_thigh", "r_foot"],
        "r_foot": ["r_foot", "r_calf"],
        "l_thigh": ["l_thigh", "torso", "l_calf"],
        "l_calf": ["l_calf", "l_thigh", "l_foot"],
        "l_foot": ["l_foot", "l_calf"],
    }
    part_names = [p[0] for p in PART_DEFS]
    mhr_face_parts = mhr_parts[mhr_faces]  # (Fm, 3)
    mhr_face_body = (~mhr_is_head[mhr_faces]).all(axis=1)

    N_corr = len(gnm_ext_idx)
    out_tri_v = np.zeros((N_corr, 3), dtype=np.int32)
    out_bary = np.zeros((N_corr, 3), dtype=np.float32)
    out_part = gnm_parts[gnm_ext_idx].astype(np.int32)
    out_weight = np.array([PART_DEFS[p][3] for p in out_part], dtype=np.float32)
    out_dist = np.zeros((N_corr,), dtype=np.float32)

    for pi, pname in enumerate(part_names):
        sel_local = np.where(out_part == pi)[0]
        if len(sel_local) == 0:
            continue
        allowed_pids = [part_names.index(nb) for nb in NEIGHBORS[pname]]
        f_mask = mhr_face_body & np.isin(mhr_face_parts, allowed_pids).any(axis=1)
        cand_faces = mhr_faces[f_mask]
        pts = vg_aligned[gnm_ext_idx[sel_local]]
        bf, bb, bd = closest_points_on_triangles_np(
            pts, vm_rest_np[cand_faces[:, 0]], vm_rest_np[cand_faces[:, 1]], vm_rest_np[cand_faces[:, 2]], k_cands=32
        )
        out_tri_v[sel_local] = cand_faces[bf]
        out_bary[sel_local] = bb
        out_dist[sel_local] = bd
        print(f"  [Part {pname:10s}] verts={len(sel_local):4d} | med={np.median(bd)*1000:.2f}mm p95={np.percentile(bd,95)*1000:.2f}mm", flush=True)

    # Trim extreme >15mm outliers at neck collar boundary (set weight lower so neck collar stays smooth!)
    collar_w = np.where(out_dist > 0.012, 0.25, 1.0).astype(np.float32)
    out_weight = out_weight * collar_w

    out_path = args.model_dir / "mhr_gnm_correspondence.npz"
    np.savez_compressed(
        out_path,
        mhr_apose_130=mhr_apose_frozen[0].cpu().numpy().astype(np.float32),
        gnm_v_idx=gnm_ext_idx.astype(np.int32),
        mhr_tri_v=out_tri_v,
        bary_w=out_bary,
        part_id=out_part,
        v_weight=out_weight,
        template_dist_m=out_dist,
    )
    print(f"=== Saved exact correspondence -> {out_path} ({N_corr} verts, overall med={np.median(out_dist)*1000:.2f}mm, p95={np.percentile(out_dist,95)*1000:.2f}mm) in {time.time()-t0:.1f}s! ===", flush=True)


# =============================================================================
# 6. Synthetic MHR Identity & Pose Samplers (Broad, Realistic, Diverse!)
# =============================================================================

def sample_random_mhr_identities(B: int, device: torch.device, real_scales: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample diverse MHR identities: shape_45 + scale_74 (covering slim/curvy/athletic/tall/short + finger lengths)."""
    # Shape 45: mixture of normal (std 1.1) and extreme (std 1.8) + slightly higher variance on first 15 PCA modes
    mode_scale = torch.linspace(1.35, 0.75, 45, device=device).unsqueeze(0)
    sigma = torch.where(torch.rand((B, 1), device=device) < 0.75, 1.05, 1.65)
    shape_45 = torch.randn((B, 45), device=device) * mode_scale * sigma

    # Scale 74 = [130:136] flexible lengths (6) + [136:204] skeletal scales (68)
    scale_74 = torch.zeros((B, 74), device=device)
    # Correlated human height/size factor + realistic per-part variations!
    global_sz = torch.randn((B, 1), device=device) * 0.22
    scale_74[:, 0:6] = torch.randn((B, 6), device=device) * 0.16
    # Body skeletal scales [9:24]: correlated with global_sz + moderate individual variation
    s_body = global_sz + torch.randn((B, 15), device=device) * 0.16
    hand_avg = 0.5 * (s_body[:, 5] + s_body[:, 6])
    s_body[:, 5] = hand_avg + torch.randn((B,), device=device) * 0.02
    s_body[:, 6] = hand_avg + torch.randn((B,), device=device) * 0.02
    scale_74[:, 9:24] = s_body
    # Finger scales [24:74] (25 right + 25 left): symmetric + natural variation
    f_r = global_sz * 0.5 + torch.randn((B, 25), device=device) * 0.14
    scale_74[:, 24:49] = f_r
    scale_74[:, 49:74] = f_r + torch.randn((B, 25), device=device) * 0.02

    # Mix 25% perturbed samples anchored around real character scale distributions (if available)
    if real_scales is not None and len(real_scales) > 0:
        n_mix = max(1, B // 4)
        pick = torch.randint(0, len(real_scales), (n_mix,), device=device)
        scale_74[:n_mix] = real_scales[pick] + torch.randn((n_mix, 74), device=device) * 0.10
        scale_74[:n_mix, 6:9] = 0.0

    return shape_45.clamp(-3.2, 3.2), scale_74.clamp(-0.9, 0.9)


def sample_random_mhr_poses(
    B: int,
    mhr_apose_130: torch.Tensor,
    device: torch.device,
    real_poses: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample diverse full-body + rich hand/digit poses (130 dims)."""
    p = mhr_apose_130.unsqueeze(0).expand(B, -1).clone()

    # Global root translation (small) + full yaw/gentle pitch-roll orientation!
    p[:, 0:3] += torch.randn((B, 3), device=device) * 0.15
    p[:, 3] += torch.randn((B,), device=device) * 0.18
    p[:, 4] += (torch.rand((B,), device=device) * 2.0 - 1.0) * math.pi  # full 360 deg yaw!
    p[:, 5] += torch.randn((B,), device=device) * 0.18

    # Spine [6:24]
    p[:, 6:24] += torch.randn((B, 18), device=device) * 0.18
    # Neck [24:27] & Head [27:30]
    p[:, 24:30] += torch.randn((B, 6), device=device) * 0.35
    # Right & Left clavicles, upper arms, elbows, wrists [30:50]
    for base in (30, 40):
        p[:, base:base + 3] += torch.randn((B, 3), device=device) * 0.25      # clavicle
        p[:, base + 3:base + 6] += torch.randn((B, 3), device=device) * 0.85  # uparm (wide!)
        p[:, base + 6] += torch.rand((B,), device=device) * 1.8 - 0.15        # elbow bend
        p[:, base + 7] += torch.randn((B,), device=device) * 0.75             # forearm twist
        p[:, base + 8:base + 10] += torch.randn((B, 2), device=device) * 0.45 # wrist
    # Right & Left legs, knees, feet, toes [50:68] + flex [122:130]
    for base in (50, 59):
        p[:, base:base + 3] += torch.randn((B, 3), device=device) * 0.45      # upleg
        p[:, base + 3] += torch.rand((B,), device=device) * 1.1 - 0.05        # knee bend
        p[:, base + 4] += torch.randn((B,), device=device) * 0.25             # lowleg twist
        p[:, base + 5:base + 9] += torch.randn((B, 4), device=device) * 0.30  # foot + ball
    p[:, 122:130] += torch.randn((B, 8), device=device) * 0.15

    # Rich diverse hand + finger gestures! [68:95] right, [95:122] left
    # Mix of: (a) open/relaxed/splayed, (b) smooth curl/fist, (c) independent digit gestures (point/pinch/peace/etc.)
    for h_base in (68, 95):
        # Thumb (7 dims: thumb0_ry/rz, thumb1_rx/ry/rz, thumb2_rz, thumb3_rz)
        p[:, h_base:h_base + 7] += torch.randn((B, 7), device=device) * 0.55
        # Splay (4 dims: index/ring/pinky/middle _ry at +7..+11)
        p[:, h_base + 7:h_base + 11] += torch.randn((B, 4), device=device) * 0.28
        # Finger curls (+11..+23 = 4 fingers x 3 phalanges rz!)
        global_curl = torch.rand((B, 1), device=device) * 1.15 - 0.15  # correlated fist/relaxed curl
        indiv_curl = torch.randn((B, 12), device=device) * 0.55        # independent finger curls!
        mix_mask = (torch.rand((B, 1), device=device) < 0.55).float()
        p[:, h_base + 11:h_base + 23] += mix_mask * global_curl + indiv_curl
        # Mild MCP twist/roll (+23..+27)
        p[:, h_base + 23:h_base + 27] += torch.randn((B, 4), device=device) * 0.15

    # Mix 25% perturbed real capture poses (if provided) so both broad synthetic AND real capture manifolds are crisp!
    if real_poses is not None and len(real_poses) > 0:
        n_mix = max(1, B // 4)
        pick = torch.randint(0, len(real_poses), (n_mix,), device=device)
        rp = real_poses[pick].clone()
        rp[:, 4] += (torch.rand((n_mix,), device=device) * 2.0 - 1.0) * math.pi  # random yaw augmentation!
        rp[:, 6:130] += torch.randn((n_mix, 124), device=device) * 0.15
        p[:n_mix] = rp

    return p


def load_real_mhr_bank(
    device: torch.device,
    motion_paths: list[Path] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Optional loader for user-supplied unlabeled MHR `.npz` motion files (key `mhr_params`: (T, 204)).

    When `motion_paths` is empty or None (the default), training runs on 100% synthetic randomly
    sampled MHR identities and poses with zero external dataset requirement.
    """
    if not motion_paths:
        return None, None
    scales_l, poses_l = [], []
    for p_mot in motion_paths:
        if p_mot.is_file():
            mp = np.load(p_mot, allow_pickle=False)["mhr_params"].astype(np.float32)
            scales_l.append(mp[0:1, 130:204])
            poses_l.append(mp[:, 0:130])
    sc = torch.from_numpy(np.concatenate(scales_l, axis=0)).to(device) if scales_l else None
    po = torch.from_numpy(np.concatenate(poses_l, axis=0)).to(device) if poses_l else None
    return sc, po


# =============================================================================
# 7. STEP 2: Multi-GPU DDP Training of Pure `MHR2GNMIdentityNet`
# =============================================================================

def setup_ddp() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda:0")


def cmd_train_identity(args: argparse.Namespace) -> None:
    rank, world, local_rank, device = setup_ddp()
    t0 = time.time()
    torch.manual_seed(100 + rank)

    gb = GNMBodyV4Torch(args.static_npz, device)
    mhr = torch.jit.load(str(args.mhr_pt), map_location=device)
    mhr.eval()
    mhr_jnames = get_mhr_joint_names(mhr)
    mhr_j_dict = {n: i for i, n in enumerate(mhr_jnames)}
    corr = CorrespondenceHelper(args.model_dir / "mhr_gnm_correspondence.npz", gb, mhr_jnames, device)
    real_scales, _ = load_real_mhr_bank(device, args.real_motion_npz)

    model = MHR2GNMIdentityNet(in_dim=171, hidden=512, n_blocks=6).to(device)
    # Auxiliary training-only rest-posture absorber (prevents MHR's ~2-5deg shape-induced posture shift
    # from leaking into z_skel or id_body; discarded at inference so IdentityNet stays 100% pure anatomy!)
    aux_rest_pose = nn.Sequential(
        nn.Linear(171, 256), nn.SiLU(), nn.Linear(256, 64 * 3 + 3)
    ).to(device)
    nn.init.zeros_(aux_rest_pose[-1].weight)
    nn.init.zeros_(aux_rest_pose[-1].bias)
    if world > 1:
        model = DDP(model, device_ids=[local_rank])
        aux_rest_pose = DDP(aux_rest_pose, device_ids=[local_rank])

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(aux_rest_pose.parameters()), lr=args.lr, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)

    # Precompute spectral + asymmetry weights for id_body modes (100,)
    k_idx = torch.arange(len(gb.idx_body), device=device, dtype=torch.float32)
    body_prior_w = (1.0 + 3.5 * gb.body_mode_asym) * (1.0 + (k_idx / 16.0) ** 2)
    z_expr = torch.zeros((args.batch_size, 72), device=device)

    # Precompute MHR exterior normal helper on template faces
    mhr_faces_t = mhr.character_torch.mesh.faces.long().to(device)
    def mhr_normals_batch(v: torch.Tensor) -> torch.Tensor:
        B, V, _ = v.shape
        v0, v1, v2 = v[:, mhr_faces_t[:, 0]], v[:, mhr_faces_t[:, 1]], v[:, mhr_faces_t[:, 2]]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        vn = torch.zeros_like(v)
        for k in range(3):
            vn.scatter_add_(1, mhr_faces_t[:, k].view(1, -1, 1).expand(B, -1, 3), fn)
        return F.normalize(vn, dim=-1, eps=1e-7)

    if rank == 0:
        print(f"=== Training MHR2GNMIdentityNet on {world} GPUs (B_eff={args.batch_size * world}, steps={args.steps}) ===", flush=True)

    m_root_i = mhr_j_dict["root"]
    for step in range(1, args.steps + 1):
        with torch.no_grad():
            shape_45, scale_74 = sample_random_mhr_identities(args.batch_size, device, real_scales)
            pose_rest = corr.mhr_apose_130.unsqueeze(0).expand(args.batch_size, -1)
            full_p = torch.cat([pose_rest, scale_74], dim=-1)
            vm_cm, skm = mhr(shape_45, full_p, z_expr)
            vm = vm_cm * 0.01
            jm = skm[:, :, :3] * 0.01
            vt = corr.map_mhr_verts(vm)
            nm_v = mhr_normals_batch(vm)
            nt = F.normalize(corr.map_mhr_verts(nm_v), dim=-1, eps=1e-7)
            feats = extract_mhr_identity_features(shape_45, scale_74, jm, mhr_j_dict)

        opt.zero_grad(set_to_none=True)
        z_skel, id_body, id_hand = model(feats)
        id_vec = gb.build_identity_batch(z_skel, id_body, id_hand)
        v_id, j_id = gb.bind_pose(id_vec)

        # Tiny training-only rest-posture alignment absorbs MHR shape-induced posture drift cleanly!
        aux_out = aux_rest_pose(feats)
        rot_aux = aux_out[:, :64 * 3].view(-1, 64, 3) * 0.25
        tr_aux = (jm[:, m_root_i] - j_id[:, 0]) + aux_out[:, 64 * 3:] * 0.08
        v_posed, j_posed = gb.forward_batch(v_id, j_id, rot_aux, tr_aux)

        # 1. Exact dense barycentric surface loss (19,284 body + hands + 10 fingers + feet!)
        diff_v = v_posed[:, corr.gnm_v_idx, :] - vt
        dist_v = torch.sqrt(torch.sum(diff_v * diff_v, dim=-1) + 1e-10)
        l_surf = torch.mean((diff_v.pow(2).sum(-1) * 180.0 + dist_v * 5.5) * corr.v_weight.unsqueeze(0))

        # 2. Surface normal alignment (marble-smooth sculpted anatomy!)
        ng = gb.vertex_normals_batch(v_posed)[:, corr.gnm_v_idx, :]
        l_nrm = torch.mean((1.0 - torch.sum(ng * nt, dim=-1)) * corr.v_weight.unsqueeze(0)) * 0.40

        # 3. Exact bone lengths + anatomical joints
        l_jnt = torch.mean(torch.sum((j_posed[:, corr.g_pos_idx] - jm[:, corr.m_pos_idx]) ** 2, dim=-1) * corr.w_pos.unsqueeze(0)) * 120.0
        g_blen = torch.norm(j_id[:, corr.gb_idx] - j_id[:, corr.ga_idx], dim=-1)
        m_blen = torch.norm(jm[:, corr.mb_idx] - jm[:, corr.ma_idx], dim=-1)
        l_blen = torch.mean(((g_blen - m_blen) ** 2) * corr.w_bone.unsqueeze(0)) * 500.0

        # 4. HARD Bilateral Mirror Symmetry + Laplacian Smoothness on pure canonical bind pose (ZERO CHEST LUMPS!)
        dv = v_id - gb.tmpl_v.unsqueeze(0)
        dv_m = dv[:, gb.mirror_idx, :].clone()
        dv_m[..., 0] = -dv_m[..., 0]
        l_sym = torch.mean((dv[:, corr.gnm_v_idx] - dv_m[:, corr.gnm_v_idx]) ** 2) * 1500.0
        l_lap = gb.laplacian_loss_batch(dv, corr.gnm_v_idx) * 35000.0

        # 5. Proper Gaussian anatomical PCA priors (keeps z_skel in ~N(0,1), id_body ultra-smooth!)
        l_prior = (
            0.14 * torch.mean(z_skel ** 2)
            + 0.15 * torch.mean(F.relu(z_skel.abs() - 2.4) ** 2)
            + 0.028 * torch.mean((id_body ** 2) * body_prior_w.unsqueeze(0))
            + 0.002 * torch.mean(id_hand ** 2)
            + 0.08 * torch.mean(rot_aux ** 2)
            + corr.biomech_pose_loss(rot_aux) * 0.5
        )

        loss = l_surf + l_nrm + l_jnt + l_blen + l_sym + l_lap + l_prior
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aux_rest_pose.parameters()), 2.0)
        opt.step()
        sched.step()

        if rank == 0 and (step in (1, 100, 300, 600, 900, 1200, args.steps) or step % 300 == 0):
            with torch.no_grad():
                body_mm = dist_v[:, corr.is_body_corr].median().item() * 1000.0
                digit_mm = dist_v[:, corr.is_digit_corr].median().item() * 1000.0
                sym_mm = torch.norm(dv[:, corr.gnm_v_idx] - dv_m[:, corr.gnm_v_idx], dim=-1).mean().item() * 1000.0
                zs_max = z_skel.abs().max().item()
                ib_max = id_body.abs().max().item()
            print(
                f"  [IdNet step {step:4d}/{args.steps}] loss={loss.item():.4f} | body_med={body_mm:.2f}mm digit_med={digit_mm:.2f}mm "
                f"sym={sym_mm:.2f}mm zs_max={zs_max:.2f} ib_max={ib_max:.2f} [{time.time()-t0:.1f}s]",
                flush=True,
            )

    if rank == 0:
        state = model.module.state_dict() if world > 1 else model.state_dict()
        out_pt = args.model_dir / "mhr2gnm_identity.pt"
        torch.save({"state_dict": state, "in_dim": 171, "hidden": 512, "n_blocks": 6}, out_pt)
        print(f"=== Saved MHR2GNMIdentityNet -> {out_pt} in {time.time()-t0:.1f}s! ===", flush=True)
    if world > 1:
        dist.destroy_process_group()


# =============================================================================
# 8. STEP 3: Multi-GPU DDP Training of Pure `MHR2GNMPoseNet` (Body + All 30 Digits!)
# =============================================================================

def cmd_train_pose(args: argparse.Namespace) -> None:
    rank, world, local_rank, device = setup_ddp()
    t0 = time.time()
    torch.manual_seed(200 + rank)

    gb = GNMBodyV4Torch(args.static_npz, device)
    mhr = torch.jit.load(str(args.mhr_pt), map_location=device)
    mhr.eval()
    mhr_jnames = get_mhr_joint_names(mhr)
    mhr_j_dict = {n: i for i, n in enumerate(mhr_jnames)}
    corr = CorrespondenceHelper(args.model_dir / "mhr_gnm_correspondence.npz", gb, mhr_jnames, device)
    real_scales, real_poses = load_real_mhr_bank(device, args.real_motion_npz)

    # Load frozen MHR2GNMIdentityNet so PoseNet trains across ALL body shapes & hand sizes!
    id_ckpt = torch.load(args.model_dir / "mhr2gnm_identity.pt", map_location=device, weights_only=True)
    id_net = MHR2GNMIdentityNet(in_dim=id_ckpt["in_dim"], hidden=id_ckpt["hidden"], n_blocks=id_ckpt["n_blocks"]).to(device)
    id_net.load_state_dict(id_ckpt["state_dict"])
    id_net.eval()
    for p in id_net.parameters():
        p.requires_grad_(False)

    model = MHR2GNMPoseNet(body_in_dim=296, hand_in_dim=252, gb_joint_names=gb.joint_names).to(device)
    if world > 1:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)
    z_expr = torch.zeros((args.batch_size, 72), device=device)
    m_root_i = mhr_j_dict["root"]
    bo0 = gb.bone_orient[0]
    with torch.no_grad():
        _, sk_mhr_zero = mhr(
            torch.zeros((1, 45), device=device),
            torch.cat([corr.mhr_apose_130[None], torch.zeros((1, 74), device=device)], dim=-1),
            torch.zeros((1, 72), device=device),
        )
        R_mhr_root_rest = quat_xyzw_to_rotmat(sk_mhr_zero[0, m_root_i, 3:7])

    if rank == 0:
        print(f"=== Training SO(3)-Equivariant MHR2GNMPoseNet on {world} GPUs (B_eff={args.batch_size * world}, steps={args.steps}) ===", flush=True)

    for step in range(1, args.steps + 1):
        with torch.no_grad():
            shape_45, scale_74 = sample_random_mhr_identities(args.batch_size, device, real_scales)
            # 1) Compute canonical GNM identity via frozen MHR2GNMIdentityNet
            pose_rest = corr.mhr_apose_130.unsqueeze(0).expand(args.batch_size, -1)
            _, sk_rest = mhr(shape_45, torch.cat([pose_rest, scale_74], dim=-1), z_expr)
            id_feats = extract_mhr_identity_features(shape_45, scale_74, sk_rest[:, :, :3] * 0.01, mhr_j_dict)
            z_skel, id_body, id_hand = id_net(id_feats)
            id_vec = gb.build_identity_batch(z_skel, id_body, id_hand)
            v_id, j_id = gb.bind_pose(id_vec)

            # 2) Sample diverse full-body + all-30-digit MHR poses!
            pose_130 = sample_random_mhr_poses(args.batch_size, corr.mhr_apose_130, device, real_poses)
            vm_cm, skm = mhr(shape_45, torch.cat([pose_130, scale_74], dim=-1), z_expr)
            vm = vm_cm * 0.01
            jm = skm[:, :, :3] * 0.01
            vt = corr.map_mhr_verts(vm)
            b_feat, rh_feat, lh_feat, R_glob = build_pose_features(
                pose_130, skm, z_skel, mhr_j_dict, R_mhr_root_rest
            )
            tr_base = jm[:, m_root_i, :] - j_id[:, 0, :]

        opt.zero_grad(set_to_none=True)
        rots, tr = model(b_feat, rh_feat, lh_feat, tr_base, R_glob, bo0)
        vg, jg = gb.forward_batch(v_id, j_id, rots, tr, expr=None)

        # 1. Global dense barycentric surface loss (body + hands + 10 fingers + feet!)
        diff_v = vg[:, corr.gnm_v_idx, :] - vt
        dist_v = torch.sqrt(torch.sum(diff_v * diff_v, dim=-1) + 1e-10)
        l_surf = torch.mean((diff_v.pow(2).sum(-1) * 160.0 + dist_v * 4.5) * corr.v_weight.unsqueeze(0))

        # 2. WRIST-LOCAL dense hand+digit vertex loss (decouples sub-mm finger precision from arm error!)
        vg_rh = vg[:, corr.gnm_v_idx[corr.is_r_hand_corr], :] - jg[:, corr.r_wrist_g:corr.r_wrist_g + 1, :]
        vt_rh = vt[:, corr.is_r_hand_corr, :] - jm[:, corr.r_wrist_m:corr.r_wrist_m + 1, :]
        vg_lh = vg[:, corr.gnm_v_idx[corr.is_l_hand_corr], :] - jg[:, corr.l_wrist_g:corr.l_wrist_g + 1, :]
        vt_lh = vt[:, corr.is_l_hand_corr, :] - jm[:, corr.l_wrist_m:corr.l_wrist_m + 1, :]
        d_rh = torch.sqrt(torch.sum((vg_rh - vt_rh) ** 2, dim=-1) + 1e-10)
        d_lh = torch.sqrt(torch.sum((vg_lh - vt_lh) ** 2, dim=-1) + 1e-10)
        l_wloc = (
            torch.mean((vg_rh - vt_rh).pow(2).sum(-1) + (vg_lh - vt_lh).pow(2).sum(-1)) * 600.0
            + (d_rh.mean() + d_lh.mean()) * 14.0
        )

        # 3. Exact 3D joint + fingertip loss
        l_jnt = torch.mean(torch.sum((jg[:, corr.g_pos_idx] - jm[:, corr.m_pos_idx]) ** 2, dim=-1) * corr.w_pos.unsqueeze(0)) * 120.0

        # 4. Exact unit bone-direction cosine loss for EVERY limb + palm + ALL 30 finger phalanges!
        ug = F.normalize(jg[:, corr.gb_idx] - jg[:, corr.ga_idx], dim=-1, eps=1e-7)
        um = F.normalize(jm[:, corr.mb_idx] - jm[:, corr.ma_idx], dim=-1, eps=1e-7)
        l_bone = torch.mean((1.0 - torch.sum(ug * um, dim=-1)) * corr.w_bone.unsqueeze(0)) * 4.5

        # 5. Biomechanical cleanliness (ZERO neck counter-twist, ZERO finger bone-axis twist!)
        l_bio = corr.biomech_pose_loss(rots) * 0.6

        loss = l_surf + l_wloc + l_jnt + l_bone + l_bio
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
        opt.step()
        sched.step()

        if rank == 0 and (step in (1, 100, 300, 600, 1000, 1400, args.steps) or step % 300 == 0):
            with torch.no_grad():
                body_mm = dist_v[:, corr.is_body_corr].median().item() * 1000.0
                digit_mm = dist_v[:, corr.is_digit_corr].median().item() * 1000.0
                wloc_mm = 0.5 * (d_rh.median().item() + d_lh.median().item()) * 1000.0
                ang_deg = torch.rad2deg(torch.acos(torch.sum(ug * um, dim=-1).clamp(-0.99999, 0.99999))).median().item()
                f_tw = torch.rad2deg(rots[:, corr.finger_all_j, 2].abs()).mean().item()
            print(
                f"  [PoseNet step {step:4d}/{args.steps}] loss={loss.item():.4f} | body={body_mm:.2f}mm digit={digit_mm:.2f}mm "
                f"wloc_hand={wloc_mm:.2f}mm bone_ang={ang_deg:.2f}deg f_twist={f_tw:.2f}deg [{time.time()-t0:.1f}s]",
                flush=True,
            )

    if rank == 0:
        state = model.module.state_dict() if world > 1 else model.state_dict()
        out_pt = args.model_dir / "mhr2gnm_pose.pt"
        torch.save({
            "state_dict": state,
            "body_in_dim": 296,
            "hand_in_dim": 252,
            "R_mhr_root_rest": R_mhr_root_rest.cpu(),
        }, out_pt)
        print(f"=== Saved SO(3)-Equivariant MHR2GNMPoseNet -> {out_pt} in {time.time()-t0:.1f}s! ===", flush=True)
    if world > 1:
        dist.destroy_process_group()


# =============================================================================
# 9. Rendering Helpers for Clay Statue QA & Multi-View Overlay QA
# =============================================================================

def render_clay_camera(V: np.ndarray, F: np.ndarray, color_v: np.ndarray, center: np.ndarray, cam_pos: np.ndarray, W: int = 440, H: int = 500, fov_y: float = 28.0) -> np.ndarray:
    fwd = center - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    up = np.array([0.0, 1.0, 0.0], np.float32)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-4:
        up = np.array([0.0, 0.0, 1.0], np.float32)
        right = np.cross(fwd, up)
    right = right / (np.linalg.norm(right) + 1e-9)
    up_c = np.cross(right, fwd)
    R = np.stack([right, -up_c, fwd], axis=0)
    vc = (V - cam_pos) @ R.T
    fy = 0.5 * H / np.tan(np.deg2rad(fov_y) * 0.5)
    K = np.array([[fy, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]], np.float32)
    tri = vc[F]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    nrm = np.cross(e1, e2)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    vd = -tri.mean(axis=1)
    vd /= np.linalg.norm(vd, axis=1, keepdims=True) + 1e-9
    front = (np.einsum("fi,fi->f", nrm, vd) > 0.0) & (tri[:, :, 2].min(axis=1) > 0.08)
    tf, nf, cf = tri[front], nrm[front], color_v[F[front]].mean(axis=1)
    order = np.argsort(-tf[:, :, 2].mean(axis=1))
    proj = np.einsum("ij,fkj->fki", K, tf[order])
    uv = np.round(proj[..., :2] / np.clip(proj[..., 2:3], 1e-4, None)).astype(np.int32)
    l1 = np.array([0.42, -0.35, -0.84], np.float32); l1 /= np.linalg.norm(l1)
    l2 = np.array([-0.60, 0.20, -0.75], np.float32); l2 /= np.linalg.norm(l2)
    shade = 0.18 + 0.68 * np.clip(nf[order] @ l1, 0.0, 1.0) + 0.22 * np.clip(nf[order] @ l2, 0.0, 1.0)
    img = np.full((H, W, 3), 24, dtype=np.uint8)
    cf_o = cf[order]
    for k in range(len(order)):
        pts = uv[k]
        if pts[:, 0].max() < 0 or pts[:, 0].min() >= W or pts[:, 1].max() < 0 or pts[:, 1].min() >= H:
            continue
        col = np.clip(cf_o[k] * shade[k], 0, 255).astype(np.uint8)
        cv2.fillConvexPoly(img, pts, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_AA)
    return img


def render_gnm_overlay(img_rgb: np.ndarray, verts_w: np.ndarray, faces: np.ndarray, is_head: np.ndarray, K: np.ndarray, c2w: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    w2c = np.linalg.inv(c2w)
    vc = (verts_w @ w2c[:3, :3].T) + w2c[:3, 3][None, :]
    tri_c = vc[faces]
    e1 = tri_c[:, 1] - tri_c[:, 0]
    e2 = tri_c[:, 2] - tri_c[:, 0]
    nrm = np.cross(e1, e2)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    view_dir = -tri_c.mean(axis=1)
    view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-9
    front = (np.einsum("fi,fi->f", nrm, view_dir) > 0.0) & (tri_c[:, :, 2].min(axis=1) > 0.2)
    tf, nf = tri_c[front], nrm[front]
    fh = is_head[faces[front]].all(axis=1)
    z_order = np.argsort(-tf[:, :, 2].mean(axis=1))
    proj = np.einsum("ij,fkj->fki", K, tf[z_order])
    uv = proj[..., :2] / np.clip(proj[..., 2:3], 1e-4, None)
    px = np.round(uv).astype(np.int32)
    light = np.array([0.25, -0.45, -0.85], dtype=np.float32)
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(nf[z_order] @ light, 0.0, 1.0)
    fh_ord = fh[z_order]
    overlay = img_rgb.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    for k in range(len(z_order)):
        pts = px[k]
        if pts[:, 0].max() < 0 or pts[:, 0].min() >= w or pts[:, 1].max() < 0 or pts[:, 1].min() >= h:
            continue
        base = (120.0, 235.0, 175.0) if fh_ord[k] else (130.0, 200.0, 245.0)
        s = float(shade[k])
        cv2.fillConvexPoly(overlay, pts, (int(base[0] * s), int(base[1] * s), int(base[2] * s)), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask, pts, 255)
    m3 = (mask > 0)[..., None]
    return np.where(m3, np.clip((1.0 - alpha) * img_rgb + alpha * overlay, 0, 255).astype(np.uint8), img_rgb)


def compute_triangulated_head_scale(lm_d, gh_neutral: np.ndarray, cams: list[dict], expr_basis_head: np.ndarray | None = None) -> float:
    """Triangulate 6-view calibrated facial landmarks via DLT to recover exact world metric head scale!"""
    P_all = np.stack([
        np.asarray(c["K"], np.float32) @ np.linalg.inv(np.asarray(c["camera_to_world"], np.float32))[:3, :]
        for c in cams
    ], axis=0)
    lm_idx = lm_d["landmark_indices"].astype(int)
    gh_lm = gh_neutral[lm_idx].astype(np.float64)
    r_h = float(np.sqrt(np.mean(np.sum((gh_lm - gh_lm.mean(0)) ** 2, axis=1))))
    scales = []
    T = len(lm_d["cam_ids"])
    for f in np.linspace(0, T - 1, min(9, T)).round().astype(int):
        cids = lm_d["cam_ids"][f].astype(int)
        uvs = lm_d["lm_uv"][f]
        val = lm_d["valid"][f] > 0.5
        if val.sum() < 3:
            continue
        pts3d = np.zeros((len(lm_idx), 3), dtype=np.float64)
        for l in range(len(lm_idx)):
            A = []
            for k in range(len(cids)):
                if not val[k]:
                    continue
                P = P_all[cids[k]]
                u, v = float(uvs[k, l, 0]), float(uvs[k, l, 1])
                A.append(u * P[2] - P[0])
                A.append(v * P[2] - P[1])
            _, _, Vt = np.linalg.svd(np.asarray(A))
            X = Vt[-1]
            pts3d[l] = X[:3] / (X[3] + 1e-12)
        r_w = float(np.sqrt(np.mean(np.sum((pts3d - pts3d.mean(0)) ** 2, axis=1))))
        if 0.80 < (r_w / r_h) < 1.25:
            scales.append(r_w / r_h)
    return float(np.median(scales)) if scales else 1.0


def build_triangle_surfels_torch(verts: torch.Tensor, ext_faces: torch.Tensor, k_scale: float = 0.54):
    v0 = verts[ext_faces[:, 0]]
    v1 = verts[ext_faces[:, 1]]
    v2 = verts[ext_faces[:, 2]]
    means = (v0 + v1 + v2) / 3.0
    e1 = v1 - v0
    e2 = v2 - v0
    t1 = F.normalize(e1, dim=-1, eps=1e-7)
    n = F.normalize(torch.cross(e1, e2, dim=-1), dim=-1, eps=1e-7)
    t2 = torch.cross(n, t1, dim=-1)
    R = torch.stack([t1, t2, n], dim=-1)
    # rotmat -> unit quaternion (w, x, y, z)
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    q0 = torch.stack([1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22], dim=-1)
    cands = torch.stack([q0, q1, q2, q3], dim=-2)
    best = torch.argmax(torch.sum(cands * cands, dim=-1), dim=-1, keepdim=True).unsqueeze(-1).expand(*R.shape[:-2], 1, 4)
    quats = F.normalize(torch.gather(cands, -2, best).squeeze(-2), dim=-1, eps=1e-8)
    d0, d1, d2 = v0 - means, v1 - means, v2 - means
    p1 = torch.maximum(torch.maximum((d0 * t1).sum(-1).abs(), (d1 * t1).sum(-1).abs()), (d2 * t1).sum(-1).abs())
    p2 = torch.maximum(torch.maximum((d0 * t2).sum(-1).abs(), (d1 * t2).sum(-1).abs()), (d2 * t2).sum(-1).abs())
    s1 = (p1 * k_scale).clamp(min=0.0005, max=0.04)
    s2 = (p2 * k_scale).clamp(min=0.0005, max=0.04)
    sn = torch.full_like(s1, 0.0005)
    return means, quats, torch.stack([s1, s2, sn], dim=-1)


def run_pose_only_hand_foot_sil_polish(
    gb: GNMBodyV4Torch,
    corr: CorrespondenceHelper,
    v_canon_t: torch.Tensor,
    j_canon_t: torch.Tensor,
    rots_in: torch.Tensor,
    tr_in: torch.Tensor,
    expr_t: torch.Tensor,
    vt_w: torch.Tensor,
    jm_w: torch.Tensor,
    ddir: Path,
    cams: list[dict],
    device: torch.device,
    n_steps: int = 35,
) -> tuple[torch.Tensor, dict]:
    """POSE-ONLY (canonical shape & ΔV_canon=0 100% FROZEN!) subtle multi-view silhouette polish
    STRICTLY inside bare-hand/forearm & bare-foot ROIs! Torso/sweater/head are 100% untouched!"""
    import gsplat

    T = len(rots_in)
    W, H = int(cams[0]["image_width"]), int(cams[0]["image_height"])
    W_h, H_h = W // 2, H // 2
    cam_ids = [cid for cid in [0, 4, 8, 12, 16, 20, 28, 36] if cid < len(cams)]
    C = len(cam_ids)
    Ks = np.stack([np.asarray(cams[cid]["K"], np.float32) for cid in cam_ids], axis=0)
    Ks[:, 0, :] *= 0.5
    Ks[:, 1, :] *= 0.5
    w2cs = np.stack([np.linalg.inv(np.asarray(cams[cid]["camera_to_world"], np.float32)) for cid in cam_ids], axis=0)
    Ks_t = torch.from_numpy(Ks).to(device)
    w2cs_t = torch.from_numpy(w2cs).to(device)

    # Load half-res BiRefNet masks in parallel
    masks_half = np.zeros((T, C, H_h, W_h), dtype=np.float32)
    def _load_c(args_c):
        ci, cid = args_c
        mdir = ddir / "fmasks" / f"{cid:02d}"
        for fi in range(T):
            m = cv2.imread(str(mdir / f"{fi:06d}.png"), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                masks_half[fi, ci] = cv2.resize(m, (W_h, H_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_load_c, list(enumerate(cam_ids))))
    masks_t = torch.from_numpy(masks_half).to(device)

    ext_m = gb.vg["skin_exterior"] | gb.vg["eyes"]
    ext_faces = torch.from_numpy(gb.triangles[ext_m[gb.triangles].all(axis=1)].astype(np.int64)).to(device)
    opacities = torch.full((len(ext_faces),), 0.985, device=device, dtype=torch.float32)
    colors1 = torch.ones((len(ext_faces), 1), device=device, dtype=torch.float32)

    # Bare-hand + bare-foot ROI vertices ONLY (zero torso/sweater!)
    part_names = [p[0] for p in PART_DEFS]
    hf_pids = [part_names.index(k) for k in (
        "r_palm", "l_palm", "r_thumb", "r_index", "r_middle", "r_ring", "r_pinky",
        "l_thumb", "l_index", "l_middle", "l_ring", "l_pinky", "r_foot", "l_foot",
    )]
    hf_v_idx = corr.gnm_v_idx[torch.isin(corr.part_id, torch.tensor(hf_pids, device=device))]
    # Exclude vertices near torso (e.g. if hands cross near sweater) by using only hand/foot projected ROI
    # Only allow pose delta on arms/wrists/fingers + ankles/toes (ZERO torso/head/hips/legs change!)
    allow_mask = torch.zeros((1, gb.num_joints, 1), device=device)
    for ji, jn in enumerate(gb.joint_names):
        if any(k in jn for k in ("arm", "elbow", "hand", "foot", "toe")) and not jn.endswith("_4"):
            allow_mask[0, ji, 0] = 1.0

    # Precompute bare-hand/foot 2D ROI masks per frame (frozen from initial pose)
    with torch.no_grad():
        vg0, _ = gb.forward_batch(v_canon_t, j_canon_t, rots_in, tr_in, expr=expr_t)
        roi_all = torch.zeros((T, C, H_h, W_h), device=device, dtype=torch.float32)
        R_c = w2cs_t[:, :3, :3]
        t_c = w2cs_t[:, :3, 3]
        hc_h, hc_w = H_h // 4, W_h // 4
        for fi in range(T):
            pts = vg0[fi, hf_v_idx]
            pc = torch.einsum("cij,nj->cni", R_c, pts) + t_c[:, None, :]
            uv = torch.einsum("cij,cnj->cni", Ks_t, pc)[..., :2] / pc[..., 2:3].clamp(min=0.2)
            u4 = (uv[..., 0] / 4.0).round().long().clamp(0, hc_w - 1)
            v4 = (uv[..., 1] / 4.0).round().long().clamp(0, hc_h - 1)
            m4 = torch.zeros((C, 1, hc_h, hc_w), device=device)
            ci_i = torch.arange(C, device=device)[:, None].expand_as(u4)
            m4[ci_i, 0, v4, u4] = 1.0
            m4 = F.max_pool2d(m4, kernel_size=9, stride=1, padding=4)
            roi_all[fi] = F.interpolate(m4, size=(H_h, W_h), mode="bilinear", align_corners=False)[:, 0]

    def eval_roi_iou(rots_eval: torch.Tensor) -> float:
        ious = []
        with torch.no_grad():
            ve, _ = gb.forward_batch(v_canon_t, j_canon_t, rots_eval, tr_in, expr=expr_t)
            for fi in range(0, T, 8):
                means, quats, scales = build_triangle_surfels_torch(ve[fi], ext_faces)
                _, al, _ = gsplat.rasterization(
                    means=means, quats=quats, scales=scales, opacities=opacities, colors=colors1,
                    viewmats=w2cs_t, Ks=Ks_t, width=W_h, height=H_h,
                    near_plane=0.1, eps2d=0.04, packed=True, rasterize_mode="classic",
                )
                pa = (al[..., 0] > 0.5).float()
                gt = (masks_t[fi] > 0.5).float()
                r = (roi_all[fi] > 0.25).float()
                inter = (pa * gt * r).sum().item()
                union = (((pa + gt) > 0.5).float() * r).sum().item()
                ious.append(inter / max(union, 1.0))
        return float(np.mean(ious)) * 100.0

    iou_before = eval_roi_iou(rots_in)
    rot_delta = nn.Parameter(torch.zeros_like(rots_in))
    opt = torch.optim.Adam([rot_delta], lr=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.001)

    for step in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        r_cur = rots_in + rot_delta * allow_mask
        vg, jg = gb.forward_batch(v_canon_t, j_canon_t, r_cur, tr_in, expr=expr_t)

        # Sample a smooth strided subset of 16 frames covering the whole clip (shifted by step % 8)
        f_start = (step - 1) % 8
        f_idx = list(range(f_start, T, 8))
        l_sil = vg.new_tensor(0.0)
        for fi in f_idx:
            means, quats, scales = build_triangle_surfels_torch(vg[fi], ext_faces)
            _, al, _ = gsplat.rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities, colors=colors1,
                viewmats=w2cs_t, Ks=Ks_t, width=W_h, height=H_h,
                near_plane=0.1, eps2d=0.04, packed=True, rasterize_mode="classic",
            )
            pa = al[..., 0].clamp(0.0, 1.0)
            gt = masks_t[fi]
            r = roi_all[fi]
            l_l1 = (torch.abs(pa - gt) * r).sum() / r.sum().clamp(min=1.0)
            inter = (pa * gt * r).sum(dim=(1, 2))
            denom = (pa * r).sum(dim=(1, 2)) + (gt * r).sum(dim=(1, 2)) + 1e-4
            l_dice = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
            l_sil = l_sil + (l_l1 * 4.5 + l_dice * 0.65)
        l_sil = l_sil / float(len(f_idx))

        # Strong MHR anchor + biomechanics (ZERO finger twist!) + temporal smoothness across ALL T frames!
        l_anc = torch.mean((rot_delta * allow_mask) ** 2) * 1.8
        l_bio = corr.biomech_pose_loss(r_cur) * 1.2
        vel_r = r_cur[1:] - r_cur[:-1]
        acc_r = r_cur[2:] - 2.0 * r_cur[1:-1] + r_cur[:-2]
        acc_v = vg[2:, hf_v_idx[::4]] - 2.0 * vg[1:-1, hf_v_idx[::4]] + vg[:-2, hf_v_idx[::4]]
        l_temp = 0.6 * torch.mean(vel_r ** 2) + 12.0 * torch.mean(acc_r ** 2) + 4500.0 * torch.mean(acc_v ** 2)
        (l_sil + l_anc + l_bio + l_temp).backward()
        torch.nn.utils.clip_grad_norm_([rot_delta], 1.5)
        opt.step()
        sched.step()

    with torch.no_grad():
        rots_out = rots_in + rot_delta * allow_mask
        iou_after = eval_roi_iou(rots_out)
    return rots_out, {"hf_roi_iou_before": iou_before, "hf_roi_iou_after": iou_after}


# =============================================================================
# 10. STEP 4: Inference + Optional Fast Polish + Drop-In V6 Output + Full QA
# =============================================================================

def cmd_infer(args: argparse.Namespace) -> None:
    t0 = time.time()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.qa_dir:
        args.qa_dir.mkdir(parents=True, exist_ok=True)

    gb = GNMBodyV4Torch(args.static_npz, device)
    mhr = torch.jit.load(str(args.mhr_pt), map_location=device)
    mhr.eval()
    mhr_jnames = get_mhr_joint_names(mhr)
    mhr_j_dict = {n: i for i, n in enumerate(mhr_jnames)}
    mhr_faces = mhr.character_torch.mesh.faces.detach().cpu().numpy().astype(np.int32)
    corr = CorrespondenceHelper(args.model_dir / "mhr_gnm_correspondence.npz", gb, mhr_jnames, device)

    # Load trained Separate Identity & Separate Pose models
    id_ckpt = torch.load(args.model_dir / "mhr2gnm_identity.pt", map_location=device, weights_only=True)
    id_net = MHR2GNMIdentityNet(in_dim=id_ckpt["in_dim"], hidden=id_ckpt["hidden"], n_blocks=id_ckpt["n_blocks"]).to(device)
    id_net.load_state_dict(id_ckpt["state_dict"])
    id_net.eval()

    pose_ckpt = torch.load(args.model_dir / "mhr2gnm_pose.pt", map_location=device, weights_only=True)
    pose_net = MHR2GNMPoseNet(body_in_dim=pose_ckpt["body_in_dim"], hand_in_dim=pose_ckpt["hand_in_dim"], gb_joint_names=gb.joint_names).to(device)
    pose_net.load_state_dict(pose_ckpt["state_dict"])
    pose_net.eval()

    # Load existing head_to_body_perm from --ref-canonical-npz or existing canonical_rig.npz in --out-dir
    ref_gnm_canon = None
    ref_cands = []
    if args.ref_canonical_npz is not None:
        ref_cands.append(args.ref_canonical_npz)
    ref_cands.extend([args.out_dir / "canonical_rig_3a.npz", args.out_dir / "canonical_rig.npz"])
    for cand in ref_cands:
        if cand.is_file():
            ref_gnm_canon = np.load(cand, allow_pickle=False)
            break
    if ref_gnm_canon is None:
        raise FileNotFoundError(
            "Could not locate a reference GNM Body canonical_rig.npz containing `head_to_body_perm`. "
            "Pass --ref-canonical-npz <path> or use `zeroshot_infer.py` for standalone body+hand transfer."
        )
    head_to_body_perm = ref_gnm_canon["head_to_body_perm"].astype(np.int64)

    # Load MHR canonical shape & scales from clip 0 (average shape across clips if multiple!)
    mw0 = np.load(args.rig_dirs[0] / "mhr_world.npz", allow_pickle=False)
    mot0 = np.load(args.rig_dirs[0] / "motion_121.npz", allow_pickle=False)
    gnm_w0 = np.load(args.rig_dirs[0] / "gnm_world.npz", allow_pickle=False)
    canon_shape_np = mw0["canonical_shape"].astype(np.float32)
    canon_scale_np = mot0["mhr_params"][0, 130:204].astype(np.float32)

    # =========================================================================
    # PART A: PURE SEPARATE IDENTITY TRANSFER (MHR canonical -> GNM canonical, ΔV_canon = 0!)
    # =========================================================================
    sh_t = torch.from_numpy(canon_shape_np)[None].to(device)
    sc_t = torch.from_numpy(canon_scale_np)[None].to(device)
    z_expr1 = torch.zeros((1, 72), device=device)
    with torch.no_grad():
        vm_rest_cm, sk_rest = mhr(sh_t, torch.cat([corr.mhr_apose_130[None], sc_t], dim=-1), z_expr1)
        vm_rest = vm_rest_cm * 0.01
        jm_rest = sk_rest[:, :, :3] * 0.01
        vt_rest = corr.map_mhr_verts(vm_rest)
        m_mid = 0.5 * (jm_rest[:, mhr_j_dict["root"]] + jm_rest[:, mhr_j_dict["c_neck"]])
        g_mid0 = 0.5 * (gb.tmpl_j[gb.joint_names.index("hips")] + gb.tmpl_j[gb.joint_names.index("neck")])
        tr_al = (g_mid0.unsqueeze(0) - m_mid).unsqueeze(1)
        vt_rest_a = vt_rest + tr_al
        jm_rest_a = jm_rest + tr_al
        id_feats = extract_mhr_identity_features(sh_t, sc_t, jm_rest, mhr_j_dict)
        z_skel_init, id_body_init, id_hand_init = id_net(id_feats)

        # Evaluate ZERO-SHOT IdentityNet accuracy!
        id_vec_zs = gb.build_identity_batch(z_skel_init, id_body_init, id_hand_init)
        vg_zs, jg_zs = gb.bind_pose(id_vec_zs)
        g_mid_zs = 0.5 * (jg_zs[:, gb.joint_names.index("hips")] + jg_zs[:, gb.joint_names.index("neck")])
        vg_zs_a = vg_zs + (g_mid0.unsqueeze(0) - g_mid_zs).unsqueeze(1)
        d_zs = torch.norm(vg_zs_a[0, corr.gnm_v_idx] - vt_rest_a[0], dim=-1) * 1000.0
        print(
            f"[{args.char_name}] ZERO-SHOT IdentityNet: body med={d_zs[corr.is_body_corr].median().item():.2f}mm "
            f"p95={torch.quantile(d_zs[corr.is_body_corr], 0.95).item():.2f}mm | "
            f"digits med={d_zs[corr.is_digit_corr].median().item():.2f}mm p95={torch.quantile(d_zs[corr.is_digit_corr], 0.95).item():.2f}mm",
            flush=True,
        )

    # Transfer exact 17,821-vert GNM Head (id_face, id_eyes, id_teeth) scaled to exact 6-view triangulated world head size!
    gh_neutral = gnm_w0["head_verts_neutral"].astype(np.float32)  # (17821, 3)
    lm_d0 = np.load(args.rig_dirs[0] / "gnm_mv_landmarks.npz", allow_pickle=False)
    cams0 = json.loads((args.data_dirs[0] / "cameras.json").read_text())["cameras"]
    world_head_scale = compute_triangulated_head_scale(lm_d0, gh_neutral, cams0)
    print(f"[{args.char_name}] Exact 6-view triangulated world head scale = {world_head_scale:.4f}", flush=True)
    head_dst_t = torch.from_numpy(head_to_body_perm).to(device)
    with torch.no_grad():
        gh_t = torch.from_numpy(gh_neutral).to(device)
        gh_c = gh_t - gh_t.mean(0, keepdim=True)
        vb_h0 = gb.tmpl_v[head_dst_t]
        vb_h0_c = vb_h0 - vb_h0.mean(0, keepdim=True)
        good_h = torch.norm(gh_c - vb_h0_c, dim=-1) < 0.035
        good_h_dst = head_dst_t[good_h]
        # Scale target head shape by exact 6-view triangulated world head scale!
        gh_good_c = (gh_t[good_h] - gh_t[good_h].mean(0, keepdim=True)) * float(world_head_scale)

    z_skel_p = nn.Parameter(z_skel_init.detach().clone())
    id_body_p = nn.Parameter(id_body_init.detach().clone())
    id_hand_p = nn.Parameter(id_hand_init.detach().clone())
    id_face_p = nn.Parameter(torch.zeros((1, len(gb.idx_face)), device=device))
    id_teeth_p = nn.Parameter(torch.zeros((1, len(gb.idx_teeth)), device=device))
    id_eyes_p = nn.Parameter(torch.zeros((1, len(gb.idx_eyes)), device=device))
    # Tiny temporary rest-posture absorber during canonical polish (discarded immediately after!)
    rot_rest_tmp = nn.Parameter(torch.zeros((1, gb.num_joints, 3), device=device))
    tr_rest_tmp = nn.Parameter((jm_rest[:, mhr_j_dict["root"]] - gb.tmpl_j[0:1]).clone())

    k_idx = torch.arange(len(gb.idx_body), device=device, dtype=torch.float32)
    body_prior_w = (1.0 + 3.5 * gb.body_mode_asym) * (1.0 + (k_idx / 16.0) ** 2)

    mhr_faces_t = mhr.character_torch.mesh.faces.long().to(device)
    with torch.no_grad():
        v0, v1, v2 = vm_rest[:, mhr_faces_t[:, 0]], vm_rest[:, mhr_faces_t[:, 1]], vm_rest[:, mhr_faces_t[:, 2]]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        vn = torch.zeros_like(vm_rest)
        for k in range(3):
            vn.scatter_add_(1, mhr_faces_t[:, k].view(1, -1, 1).expand(1, -1, 3), fn)
        nt_rest = F.normalize(corr.map_mhr_verts(F.normalize(vn, dim=-1, eps=1e-7)), dim=-1, eps=1e-7)

    id_steps = args.id_polish_steps
    opt_id = torch.optim.Adam([
        {"params": [z_skel_p, id_body_p, id_hand_p], "lr": 0.012},
        {"params": [id_face_p, id_teeth_p, id_eyes_p], "lr": 0.04},
        {"params": [rot_rest_tmp], "lr": 0.015},
        {"params": [tr_rest_tmp], "lr": 0.006},
    ])
    sched_id = torch.optim.lr_scheduler.CosineAnnealingLR(opt_id, T_max=max(1, id_steps), eta_min=0.001)
    um_rest = F.normalize(jm_rest[:, corr.mb_idx] - jm_rest[:, corr.ma_idx], dim=-1, eps=1e-7)
    for it in range(1, id_steps + 1):
        opt_id.zero_grad(set_to_none=True)
        id_v = gb.build_identity_batch(z_skel_p, id_body_p, id_hand_p, id_face_p, id_teeth_p, id_eyes_p)
        vg_bind, jg_bind = gb.bind_pose(id_v)
        vg_p, jg_p = gb.forward_batch(vg_bind, jg_bind, rot_rest_tmp, tr_rest_tmp)

        diff_v = vg_p[:, corr.gnm_v_idx] - vt_rest
        dist_v = torch.sqrt(torch.sum(diff_v * diff_v, dim=-1) + 1e-10)
        l_surf = torch.mean((diff_v.pow(2).sum(-1) * 180.0 + dist_v * 5.5) * corr.v_weight.unsqueeze(0))
        ng = gb.vertex_normals_batch(vg_p)[:, corr.gnm_v_idx]
        l_nrm = torch.mean((1.0 - torch.sum(ng * nt_rest, dim=-1)) * corr.v_weight.unsqueeze(0)) * 0.40
        l_jnt = torch.mean(torch.sum((jg_p[:, corr.g_pos_idx] - jm_rest[:, corr.m_pos_idx]) ** 2, dim=-1) * corr.w_pos.unsqueeze(0)) * 120.0
        ug_p = F.normalize(jg_p[:, corr.gb_idx] - jg_p[:, corr.ga_idx], dim=-1, eps=1e-7)
        l_bdir = torch.mean((1.0 - torch.sum(ug_p * um_rest, dim=-1)) * corr.w_bone.unsqueeze(0)) * 4.0
        g_bl = torch.norm(jg_bind[:, corr.gb_idx] - jg_bind[:, corr.ga_idx], dim=-1)
        m_bl = torch.norm(jm_rest[:, corr.mb_idx] - jm_rest[:, corr.ma_idx], dim=-1)
        l_bl = torch.mean(((g_bl - m_bl) ** 2) * corr.w_bone.unsqueeze(0)) * 500.0

        # Exact GNM Head 17,821-vert transfer on canonical bind pose (strong weight locks z_skel world head scale!)
        vh_p = vg_bind[0, good_h_dst]
        vh_pc = vh_p - vh_p.mean(0, keepdim=True)
        l_head = torch.mean(torch.sum((vh_pc - gh_good_c) ** 2, dim=-1)) * 3200.0

        # HARD bilateral symmetry + marble-smooth Laplacian on pure canonical bind pose!
        dv = vg_bind - gb.tmpl_v.unsqueeze(0)
        dv_m = dv[:, gb.mirror_idx].clone()
        dv_m[..., 0] = -dv_m[..., 0]
        l_sym = torch.mean((dv[:, corr.gnm_v_idx] - dv_m[:, corr.gnm_v_idx]) ** 2) * 1500.0
        l_lap = gb.laplacian_loss_batch(dv, corr.gnm_v_idx) * 35000.0

        l_prior = (
            0.14 * torch.mean(z_skel_p ** 2)
            + 0.15 * torch.mean(F.relu(z_skel_p.abs() - 2.4) ** 2)
            + 0.028 * torch.mean((id_body_p ** 2) * body_prior_w.unsqueeze(0))
            + 0.002 * torch.mean(id_hand_p ** 2)
            + 0.001 * torch.mean(id_face_p ** 2)
            + 0.002 * torch.mean(id_teeth_p ** 2)
            + 0.002 * torch.mean(id_eyes_p ** 2)
            + 0.08 * torch.mean(rot_rest_tmp ** 2)
            + corr.biomech_pose_loss(rot_rest_tmp) * 0.5
        )
        (l_surf + l_nrm + l_jnt + l_bdir + l_bl + l_head + l_sym + l_lap + l_prior).backward()
        opt_id.step()
        sched_id.step()

    # Dedicated clean 160-step GNM Head (id_face, id_teeth, id_eyes) lock (ZERO effect on body verts!)
    opt_head = torch.optim.Adam([id_face_p, id_teeth_p, id_eyes_p], lr=0.05)
    for _ in range(160):
        opt_head.zero_grad(set_to_none=True)
        id_v = gb.build_identity_batch(z_skel_p.detach(), id_body_p.detach(), id_hand_p.detach(), id_face_p, id_teeth_p, id_eyes_p)
        vg_bind, _ = gb.bind_pose(id_v)
        vh_p = vg_bind[0, good_h_dst]
        vh_pc = vh_p - vh_p.mean(0, keepdim=True)
        l_h = torch.mean(torch.sum((vh_pc - gh_good_c) ** 2, dim=-1)) * 2000.0
        l_hr = 0.0004 * (id_face_p ** 2).mean() + 0.001 * (id_teeth_p ** 2).mean() + 0.001 * (id_eyes_p ** 2).mean()
        (l_h + l_hr).backward()
        opt_head.step()

    with torch.no_grad():
        id_vec_final = gb.build_identity_batch(z_skel_p, id_body_p, id_hand_p, id_face_p, id_teeth_p, id_eyes_p)[0]
        v_canon_t, j_canon_t = gb.bind_pose(id_vec_final)
        vg_chk, _ = gb.forward_batch(v_canon_t, j_canon_t, rot_rest_tmp, tr_rest_tmp)
        vb_g, vb_m = vg_chk[0, corr.gnm_v_idx[corr.is_body_corr]], vt_rest[0, corr.is_body_corr]
        vd_g, vd_m = vg_chk[0, corr.gnm_v_idx[corr.is_digit_corr]], vt_rest[0, corr.is_digit_corr]
        cb = torch.cdist(vb_g[::2], vb_m[::2]).min(1).values * 1000.0
        cd = torch.cdist(vd_g, vd_m).min(1).values * 1000.0
        canon_body_med = cb.median().item()
        canon_body_p95 = torch.quantile(cb, 0.95).item()
        canon_digit_med = cd.median().item()
        canon_digit_p95 = torch.quantile(cd, 0.95).item()
        g_mid_f = 0.5 * (j_canon_t[gb.joint_names.index("hips")] + j_canon_t[gb.joint_names.index("neck")])
        print(
            f"[{args.char_name}] FINAL Canonical Statue (ΔV=0, surface Chamfer): body med={canon_body_med:.2f}mm p95={canon_body_p95:.2f}mm | "
            f"digits med={canon_digit_med:.2f}mm p95={canon_digit_p95:.2f}mm | "
            f"max|id_body|={id_body_p.abs().max().item():.2f}, max|z_skel|={z_skel_p.abs().max().item():.2f}",
            flush=True,
        )

    # =========================================================================
    # PART B: SEPARATE POSE + DIGIT TRANSFER (ALL CLIPS, CANONICAL ID 100% FROZEN!)
    # =========================================================================
    l_eye_j = gb.joint_names.index("left_eye")
    r_eye_j = gb.joint_names.index("right_eye")
    metrics_summary: dict = {
        "char_name": args.char_name,
        "canonical_body_med_mm": canon_body_med,
        "canonical_body_p95_mm": canon_body_p95,
        "canonical_digit_med_mm": canon_digit_med,
        "canonical_digit_p95_mm": canon_digit_p95,
        "clips": {},
    }

    for rdir, ddir in zip(args.rig_dirs, args.data_dirs):
        cname = rdir.name
        t_c = time.time()
        mw = np.load(rdir / "mhr_world.npz", allow_pickle=False)
        mot = np.load(rdir / "motion_121.npz", allow_pickle=False)
        gnm_w = np.load(rdir / "gnm_world.npz", allow_pickle=False)
        lm_d = np.load(rdir / "gnm_mv_landmarks.npz", allow_pickle=False)
        cams = json.loads((ddir / "cameras.json").read_text())["cameras"]

        mp_all = mot["mhr_params"].astype(np.float32)  # (T, 204)
        T = len(mp_all)
        R_r2w = torch.from_numpy(mw["rig_to_world_R"].astype(np.float32)).to(device)  # (3, 3)
        wt_all = torch.from_numpy(mw["world_t"][:T].astype(np.float32)).to(device)    # (T, 3)
        expr_t = torch.from_numpy(gnm_w["per_frame_expr"][:T].astype(np.float32)).to(device)
        eyes_t = torch.from_numpy(gnm_w["per_frame_rots"][:T, 2:4, :].astype(np.float32)).to(device)

        # Evaluate exact MHR posed vertices & skeleton in MHR rig space AND calibrated world space!
        with torch.no_grad():
            sh_b = torch.from_numpy(mw["canonical_shape"].astype(np.float32))[None].expand(T, -1).to(device)
            mp_t = torch.from_numpy(mp_all).to(device)
            vm_rig_cm, sk_rig = mhr(sh_b, mp_t, torch.zeros((T, 72), device=device))
            vm_rig = vm_rig_cm * 0.01
            jm_rig = sk_rig[:, :, :3] * 0.01

            # Zero-shot SO(3)-equivariant PoseNet prediction in MHR rig space (~5ms for 121 frames!!)
            R_mhr_root_rest = pose_ckpt["R_mhr_root_rest"].to(device)
            b_feat, rh_feat, lh_feat, R_glob_rig = build_pose_features(
                mp_t[:, :130], sk_rig, z_skel_p.detach().expand(T, -1), mhr_j_dict, R_mhr_root_rest
            )
            tr_base_rig = jm_rig[:, mhr_j_dict["root"], :] - j_canon_t[0:1, :]
            rots_rig_zs, tr_rig_zs = pose_net(b_feat, rh_feat, lh_feat, tr_base_rig, R_glob_rig, gb.bone_orient[0])

            # Apply exact rig_to_world rotation R_r2w and translation wt_all to GNM root!
            # GNM root rotation in world: R_root_w = R_r2w @ R_root_rig (in bone_orient[0] local coords!)
            bo0 = gb.bone_orient[0]  # (3, 3)
            R_root_rig_w = axis_angle_to_rotmat(torch.einsum("mn,bn->bm", bo0, rots_rig_zs[:, 0, :]))
            R_root_world_w = torch.einsum("ij,bjk->bik", R_r2w, R_root_rig_w)
            aa_root_world_w = rotmat_to_axis_angle(R_root_world_w)
            rots_init = rots_rig_zs.clone()
            rots_init[:, 0, :] = torch.einsum("mn,bm->bn", bo0, aa_root_world_w)
            rots_init[:, l_eye_j, :] = eyes_t[:, 0, :]
            rots_init[:, r_eye_j, :] = eyes_t[:, 1, :]
            # Root translation: t_gnm_world = R_r2w @ (j_canon[0] + tr_rig) + wt_all - j_canon[0]
            j0_pos_rig = j_canon_t[0:1, :] + tr_rig_zs
            tr_init = torch.einsum("ij,bj->bi", R_r2w, j0_pos_rig) + wt_all - j_canon_t[0:1, :]

            # Target MHR vertices & joints in calibrated world space!
            vm_w = torch.einsum("ij,bnj->bni", R_r2w, vm_rig) + wt_all.unsqueeze(1)
            jm_w = torch.einsum("ij,bnj->bni", R_r2w, jm_rig) + wt_all.unsqueeze(1)
            vt_w = corr.map_mhr_verts(vm_w)

            # Evaluate ZERO-SHOT PoseNet accuracy!
            vg_zs, jg_zs = gb.forward_batch(v_canon_t, j_canon_t, rots_init, tr_init, expr=expr_t)
            d_pzs = torch.norm(vg_zs[:, corr.gnm_v_idx] - vt_w, dim=-1) * 1000.0
            print(
                f"  [{cname}] ZERO-SHOT PoseNet ({T} frames): body med={d_pzs[:, corr.is_body_corr].median().item():.2f}mm "
                f"p95={torch.quantile(d_pzs[:, corr.is_body_corr], 0.95).item():.2f}mm | "
                f"digits med={d_pzs[:, corr.is_digit_corr].median().item():.2f}mm "
                f"p95={torch.quantile(d_pzs[:, corr.is_digit_corr], 0.95).item():.2f}mm",
                flush=True,
            )

        # Prepare 6-view GNM facial landmarks
        lm_v = torch.from_numpy(head_to_body_perm[lm_d["landmark_indices"].astype(np.int64)]).to(device)
        lm_uv = torch.from_numpy(lm_d["lm_uv"][:T].astype(np.float32)).to(device)
        lm_w = torch.from_numpy((lm_d["lm_weight"][:T] * lm_d["valid"][:T, :, None]).astype(np.float32)).to(device)
        lm_w = lm_w / lm_w.mean().clamp(min=1e-6)
        P_all = np.stack([
            np.asarray(c["K"], np.float32) @ np.linalg.inv(np.asarray(c["camera_to_world"], np.float32))[:3, :]
            for c in cams
        ], axis=0)
        P_lm = torch.from_numpy(P_all[lm_d["cam_ids"][:T].astype(np.int64)].astype(np.float32)).to(device)

        # Batched Joint Temporal + Dense MHR + Bone-Dir + 6-View Landmark Polish (ALL T frames jointly, ID 100% FROZEN!)
        rots_p = nn.Parameter(rots_init.detach().clone())
        tr_p = nn.Parameter(tr_init.detach().clone())
        eye_mask = torch.ones((1, gb.num_joints, 1), device=device)
        eye_mask[0, l_eye_j, 0] = 0.0
        eye_mask[0, r_eye_j, 0] = 0.0
        # Zero out leaf fingertip joints (thumb_4, index_4, etc. have no children)
        for ji, jn in enumerate(gb.joint_names):
            if jn.endswith("_4"):
                eye_mask[0, ji, 0] = 0.0

        opt_p = torch.optim.Adam([
            {"params": [rots_p], "lr": 0.015},
            {"params": [tr_p], "lr": 0.004},
        ])
        n_polish = args.pose_polish_steps
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(1, n_polish), eta_min=0.001)

        # Downweight MHR neck/head 3D joint pull slightly so 6-view sub-pixel GNM facial landmarks lock <2.0 px cleanly!
        w_pos_inf = corr.w_pos.clone()
        for ji_k, (gn_k, _, _) in enumerate(JOINT_POS_MAP):
            if gn_k in ("neck", "head"):
                w_pos_inf[ji_k] = 0.35

        um_w = F.normalize(jm_w[:, corr.mb_idx] - jm_w[:, corr.ma_idx], dim=-1, eps=1e-7)
        for it in range(1, n_polish + 1):
            opt_p.zero_grad(set_to_none=True)
            r_cur = rots_p * eye_mask + rots_init * (1.0 - eye_mask)
            vg, jg = gb.forward_batch(v_canon_t, j_canon_t, r_cur, tr_p, expr=expr_t)

            # 1. Dense barycentric MHR surface loss (ALL T frames simultaneously -> ZERO f%3 sawtooth!)
            diff_v = vg[:, corr.gnm_v_idx] - vt_w
            dist_v = torch.sqrt(torch.sum(diff_v * diff_v, dim=-1) + 1e-10)
            l_surf = torch.mean((diff_v.pow(2).sum(-1) * 180.0 + dist_v * 4.0) * corr.v_weight.unsqueeze(0))

            # 2. Wrist-local hand+digit dense surface loss
            vg_rh = vg[:, corr.gnm_v_idx[corr.is_r_hand_corr]] - jg[:, corr.r_wrist_g:corr.r_wrist_g + 1]
            vt_rh = vt_w[:, corr.is_r_hand_corr] - jm_w[:, corr.r_wrist_m:corr.r_wrist_m + 1]
            vg_lh = vg[:, corr.gnm_v_idx[corr.is_l_hand_corr]] - jg[:, corr.l_wrist_g:corr.l_wrist_g + 1]
            vt_lh = vt_w[:, corr.is_l_hand_corr] - jm_w[:, corr.l_wrist_m:corr.l_wrist_m + 1]
            l_wloc = torch.mean((vg_rh - vt_rh).pow(2).sum(-1) + (vg_lh - vt_lh).pow(2).sum(-1)) * 550.0

            # 3. Exact 3D joint + fingertip + unit bone-direction alignment
            l_jnt = torch.mean(torch.sum((jg[:, corr.g_pos_idx] - jm_w[:, corr.m_pos_idx]) ** 2, dim=-1) * w_pos_inf.unsqueeze(0)) * 100.0
            ug = F.normalize(jg[:, corr.gb_idx] - jg[:, corr.ga_idx], dim=-1, eps=1e-7)
            l_bone = torch.mean((1.0 - torch.sum(ug * um_w, dim=-1)) * corr.w_bone.unsqueeze(0)) * 5.0

            # 4. 6-view GNM facial landmark lock (<2.0 px!)
            vl = vg[:, lm_v, :]
            vl_h = torch.cat([vl, torch.ones((T, vl.shape[1], 1), device=device)], dim=-1)
            pr = torch.einsum("tkij,tlj->tkli", P_lm, vl_h)
            uv_p = pr[..., :2] / pr[..., 2:3].clamp(min=0.1)
            ad = torch.sqrt(torch.sum((uv_p - lm_uv) ** 2, dim=-1) + 1e-6)
            l_lm = torch.mean(torch.where(ad < 4.0, 0.5 * ad * ad, 4.0 * (ad - 2.0)) * lm_w) * 0.75

            # 5. Biomechanics (ZERO neck twist, ZERO finger twist) + strong temporal smoothness (<1.5mm accel!)
            l_bio = corr.biomech_pose_loss(r_cur) * 0.7
            vel_r = r_cur[1:] - r_cur[:-1]
            acc_r = r_cur[2:] - 2.0 * r_cur[1:-1] + r_cur[:-2]
            acc_t = tr_p[2:] - 2.0 * tr_p[1:-1] + tr_p[:-2]
            acc_v = vg[2:, corr.gnm_v_idx[::4]] - 2.0 * vg[1:-1, corr.gnm_v_idx[::4]] + vg[:-2, corr.gnm_v_idx[::4]]
            l_temp = (
                0.55 * torch.mean(vel_r ** 2)
                + 9.5 * torch.mean(acc_r ** 2)
                + 55.0 * torch.mean(acc_t ** 2)
                + 4500.0 * torch.mean(acc_v ** 2)
            )

            loss = l_surf + l_wloc + l_jnt + l_bone + l_lm + l_bio + l_temp
            loss.backward()
            torch.nn.utils.clip_grad_norm_([rots_p, tr_p], 2.5)
            opt_p.step()
            sched_p.step()

        with torch.no_grad():
            r_fin = rots_p * eye_mask + rots_init * (1.0 - eye_mask)

        hf_sil_info = {}
        if args.hand_foot_sil_polish:
            r_fin, hf_sil_info = run_pose_only_hand_foot_sil_polish(
                gb, corr, v_canon_t, j_canon_t, r_fin.detach(), tr_p.detach(),
                expr_t, vt_w, jm_w, ddir, cams, device, n_steps=36,
            )
            print(
                f"  [{cname}] Pose-Only Bare-Hand/Foot Sil Polish: ROI IoU {hf_sil_info['hf_roi_iou_before']:.2f}% -> {hf_sil_info['hf_roi_iou_after']:.2f}%",
                flush=True,
            )

        with torch.no_grad():
            vg_fin, jg_fin = gb.forward_batch(v_canon_t, j_canon_t, r_fin, tr_p, expr=expr_t)
            d_fin_p = torch.norm(vg_fin[:, corr.gnm_v_idx] - vt_w, dim=-1) * 1000.0
            body_bary_med = d_fin_p[:, corr.is_body_corr].median().item()
            dig_bary_med = d_fin_p[:, corr.is_digit_corr].median().item()
            # Exact surface-to-surface Chamfer distance (MHR <-> GNM) across sampled frames!
            cb_l, cd_l = [], []
            for fi in range(0, T, 4):
                vb_g = vg_fin[fi, corr.gnm_v_idx[corr.is_body_corr]][::2]
                vb_m = vt_w[fi, corr.is_body_corr][::2]
                vd_g = vg_fin[fi, corr.gnm_v_idx[corr.is_digit_corr]]
                vd_m = vt_w[fi, corr.is_digit_corr]
                d2b = torch.cdist(vb_g, vb_m)
                d2d = torch.cdist(vd_g, vd_m)
                cb_l.append(torch.cat([d2b.min(1).values, d2b.min(0).values]) * 1000.0)
                cd_l.append(torch.cat([d2d.min(1).values, d2d.min(0).values]) * 1000.0)
            cb_all = torch.cat(cb_l)
            cd_all = torch.cat(cd_l)
            body_med = cb_all.median().item()
            body_p95 = torch.quantile(cb_all, 0.95).item()
            dig_med = cd_all.median().item()
            dig_p95 = torch.quantile(cd_all, 0.95).item()

            # Landmark median px
            vl = vg_fin[:, lm_v, :]
            pr = torch.einsum("tkij,tlj->tkli", P_lm, torch.cat([vl, torch.ones((T, vl.shape[1], 1), device=device)], dim=-1))
            ad_fin = torch.sqrt(torch.sum((pr[..., :2] / pr[..., 2:3].clamp(min=0.1) - lm_uv) ** 2, dim=-1) + 1e-6)
            valid_lm = lm_w > 0
            lm_med_px = ad_fin[valid_lm].median().item()

            # Vertex temporal accel mm
            vw_np = vg_fin.cpu().numpy().astype(np.float32)
            acc_mm = np.linalg.norm(vw_np[2:] - 2.0 * vw_np[1:-1] + vw_np[:-2], axis=-1) * 1000.0
            acc_mean = float(acc_mm.mean())
            acc_p95 = float(np.percentile(acc_mm, 95))
            neck_tw_max = float(np.rad2deg(np.abs(r_fin[:, corr.neck_j, 2].cpu().numpy())).max())
            fing_tw_mean = float(np.rad2deg(np.abs(r_fin[:, corr.finger_all_j, 2].cpu().numpy())).mean())
            print(
                f"  [{cname}] FINAL ({time.time()-t_c:.1f}s): surf_chamf body med={body_med:.2f}mm p95={body_p95:.2f}mm (bary={body_bary_med:.2f}mm) | "
                f"digits med={dig_med:.2f}mm p95={dig_p95:.2f}mm (bary={dig_bary_med:.2f}mm) | lm_med={lm_med_px:.2f}px | "
                f"accel mean={acc_mean:.3f}mm p95={acc_p95:.3f}mm | neck_tw_max={neck_tw_max:.1f}deg fing_tw={fing_tw_mean:.2f}deg",
                flush=True,
            )
            metrics_summary["clips"][cname] = {
                "body_med_mm": body_med, "body_p95_mm": body_p95, "body_bary_med_mm": body_bary_med,
                "digits_med_mm": dig_med, "digits_p95_mm": dig_p95, "digits_bary_med_mm": dig_bary_med,
                "lm_med_px": lm_med_px,
                "accel_mean_mm": acc_mean, "accel_p95_mm": acc_p95,
                "neck_twist_max_deg": neck_tw_max, "finger_twist_mean_deg": fing_tw_mean,
            }

        # Save drop-in motion_121.npz!
        sub_out = args.out_dir / cname
        sub_out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            sub_out / "motion_121.npz",
            verts_world=vw_np,
            mhr_params=mp_all,
            gnm_body_rotations=r_fin.cpu().numpy().astype(np.float32),
            gnm_body_translation=tr_p.detach().cpu().numpy().astype(np.float32),
            rig_to_world_R=np.eye(3, dtype=np.float32),
            per_frame_oxr=mot["per_frame_oxr"].astype(np.float32),
            frontal_cam_ids=mot["frontal_cam_ids"],
            frontal_crop_boxes=mot["frontal_crop_boxes"],
        )

        # Render 4x4 multi-view overlay QA sheet (f=0,30,75,110 x c=0,4,12,20)!
        is_head_np = gb.vg["head"].astype(bool)
        faces_np = gb.triangles
        qa_frames = [0, 30, 75, min(110, T - 1)]
        qa_cams = [0, 4, 12, 20]
        rows = []
        for fi in qa_frames:
            tiles = []
            for cid in qa_cams:
                img = cv2.cvtColor(cv2.imread(str(ddir / "images" / f"{cid:02d}" / f"{fi:06d}.jpg")), cv2.COLOR_BGR2RGB)
                ov = render_gnm_overlay(
                    img, vw_np[fi], faces_np, is_head_np,
                    np.asarray(cams[cid]["K"], np.float32),
                    np.asarray(cams[cid]["camera_to_world"], np.float32),
                )
                tile = cv2.resize(ov, (320, 580), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"MHR2GNM f={fi:03d} c={cid:02d}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
        ov_img = Image.fromarray(np.vstack(rows))
        ov_img.save(sub_out / "rig_tracking_qa_mhr2gnm.jpg", quality=92)
        if args.qa_dir:
            tag = "apose" if "apose" in cname else ("dynamic" if "dynamic" in cname else cname)
            ov_img.save(args.qa_dir / f"mhr2gnm_overlay_{tag}.jpg", quality=92)

    # =========================================================================
    # PART C: Save Drop-In canonical_rig.npz (ΔV_canon = 0) & Close-Up Motion Files!
    # =========================================================================
    v_canon_np = v_canon_t.cpu().numpy().astype(np.float32)
    id_vec_np = id_vec_final.cpu().numpy().astype(np.float32)
    faces_np = gb.triangles
    is_head_np = gb.vg["head"].astype(bool)
    is_organ_np = (gb.vg["eyes"] | gb.vg["teeth"] | gb.vg["gums"] | gb.vg["tongue"] | gb.vg["mouth_sock"]).astype(bool)

    # Recompute exact GNM Head -> GNM Body rigid alignment for close-ups
    A_h = gh_neutral[good_h.cpu().numpy()].astype(np.float64)
    B_h = v_canon_np[good_h_dst.cpu().numpy()].astype(np.float64)
    muA, muB = A_h.mean(0), B_h.mean(0)
    U, S_v, Vt = np.linalg.svd((B_h - muB).T @ (A_h - muA))
    sgn = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R_h2b = (U @ sgn @ Vt).astype(np.float32)
    s_h2b = float((S_v * np.diag(sgn)).sum() / ((A_h - muA) ** 2).sum())
    t_h2b = (muB - s_h2b * (R_h2b @ muA)).astype(np.float32)
    h_mm = np.linalg.norm(s_h2b * (A_h @ R_h2b.T) + t_h2b - B_h, axis=-1) * 1000.0
    print(f"[{args.char_name}] Canonical GNM Head match: scale={s_h2b:.4f}, med={np.median(h_mm):.2f}mm, p95={np.percentile(h_mm,95):.2f}mm", flush=True)

    canon_out = dict(ref_gnm_canon)
    canon_out["vertices"] = v_canon_np
    canon_out["gnm_body_identity"] = id_vec_np
    canon_out["gnm_body_delta_v_canon"] = np.zeros_like(v_canon_np)
    canon_out["head_to_body_R"] = R_h2b
    canon_out["head_to_body_scale"] = np.float32(s_h2b)
    canon_out["head_to_body_t"] = t_h2b
    np.savez_compressed(args.out_dir / "canonical_rig.npz", **canon_out)

    # Update all 4 close-up motion files (`cu_{expr,turn,talk,midbody}_data/closeup_motion.npz`)
    rig0_dir = args.rig_dirs[0]
    with torch.no_grad():
        for kind in ("expr", "turn", "talk", "midbody"):
            cg_path = rig0_dir / f"cu_{kind}_gnm.npz"
            old_cu = rig0_dir / f"cu_{kind}_data"
            if not cg_path.is_file() or not old_cu.is_dir():
                continue
            cg = np.load(cg_path, allow_pickle=False)
            K_cu = cg["K"].astype(np.float32)
            R_hc_all = cg["head_to_cam_R"].astype(np.float64)
            t_hc_all = cg["head_to_cam_t"].astype(np.float64)
            flip_yz = np.diag([1.0, -1.0, -1.0]) if float(np.median(t_hc_all[:, 2])) < 0 else np.eye(3)
            T_cu = len(R_hc_all)
            expr_cu = torch.from_numpy(cg["per_frame_expr"].astype(np.float32)[:T_cu]).to(device)
            rots_cu_h = cg["per_frame_rots"].astype(np.float32)[:T_cu]
            oxr_cu = cg["per_frame_oxr"].astype(np.float32)[:T_cu]
            rots_b = torch.zeros((T_cu, gb.num_joints, 3), device=device, dtype=torch.float32)
            rots_b[:, l_eye_j, :] = torch.from_numpy(rots_cu_h[:, 2, :]).to(device)
            rots_b[:, r_eye_j, :] = torch.from_numpy(rots_cu_h[:, 3, :]).to(device)
            v_cu, _ = gb.forward_batch(v_canon_t, j_canon_t, rots_b, torch.zeros((T_cu, 3), device=device), expr=expr_cu)

            w2c_cu = np.zeros((T_cu, 4, 4), dtype=np.float32)
            R_h2b_64, t_h2b_64 = R_h2b.astype(np.float64), t_h2b.astype(np.float64)
            for t in range(T_cu):
                R_hc = flip_yz @ R_hc_all[t]
                t_hc = flip_yz @ t_hc_all[t]
                R_w2c = R_hc @ R_h2b_64.T
                t_w2c = float(s_h2b) * t_hc - R_w2c @ t_h2b_64
                M = np.eye(4, dtype=np.float64)
                M[:3, :3], M[:3, 3] = R_w2c, t_w2c
                w2c_cu[t] = M.astype(np.float32)

            out_cu = args.out_dir / f"cu_{kind}_data"
            out_cu.mkdir(parents=True, exist_ok=True)
            for sub in ("images", "fmasks"):
                dst = out_cu / sub
                if not dst.exists():
                    dst.symlink_to(old_cu / sub)
            np.savez_compressed(
                out_cu / "closeup_motion.npz",
                verts_world=v_cu.cpu().numpy().astype(np.float32),
                mhr_params=np.repeat(mot0["mhr_params"][0:1].astype(np.float32), T_cu, axis=0),
                per_frame_oxr=oxr_cu,
                K=K_cu,
                w2c_seq=w2c_cu,
                width=cg["width"],
                height=cg["height"],
            )

    # =========================================================================
    # PART D: Render 2x4 Side-by-Side Clay Statue QA (GNM Body V4 vs MHR Canonical!)
    #         Views: Torso | Left+Right Hands Close-up | Legs | Feet
    # =========================================================================
    ext_m = gb.vg["skin_exterior"] | gb.vg["eyes"]
    ext_faces = faces_np[ext_m[faces_np].all(axis=1)]
    col_gnm = np.full((gb.num_verts, 3), [192, 204, 224], np.float32)
    col_gnm[is_head_np] = [175, 228, 192]
    col_gnm[gb.vg["left_hand"] | gb.vg["right_hand"]] = [235, 205, 190]

    # Align MHR canonical mesh (in GNM A-pose) to GNM canonical mesh for side-by-side comparison!
    vm_statue = (vm_rest[0] + (g_mid0 - m_mid[0]).unsqueeze(0)).cpu().numpy()
    vg_statue = (v_canon_t + (g_mid0 - g_mid_f).unsqueeze(0)).cpu().numpy()
    jg_statue = (j_canon_t + (g_mid0 - g_mid_f).unsqueeze(0)).cpu().numpy()
    mhr_W = get_mhr_skinning_weights(mhr, len(mhr_jnames))
    mhr_head_m = mhr_W[:, _match_joint_keywords(mhr_jnames, ["c_head", "c_jaw", "c_teeth", "c_tongue", "r_eye", "l_eye"])].sum(1) > 0.45
    mhr_hand_m = mhr_W[:, _match_joint_keywords(mhr_jnames, ["wrist", "thumb", "index", "middle", "ring", "pinky"])].sum(1) > 0.45
    col_mhr = np.full((len(vm_statue), 3), [192, 204, 224], np.float32)
    col_mhr[mhr_head_m] = [175, 228, 192]
    col_mhr[mhr_hand_m] = [235, 205, 190]

    # Camera specs for 4 crisp close-up anatomical views: Torso, Hands (R+L stacked!), Legs, Feet!
    chest_c = jg_statue[gb.joint_names.index("spine_3")] + np.array([0.0, 0.04, 0.0], np.float32)
    rh_c = jg_statue[gb.joint_names.index("right_hand_middle_1")]
    lh_c = jg_statue[gb.joint_names.index("left_hand_middle_1")]
    legs_c = 0.5 * (jg_statue[gb.joint_names.index("right_knee")] + jg_statue[gb.joint_names.index("left_knee")]) + np.array([0.0, 0.14, 0.0], np.float32)
    feet_c = 0.5 * (jg_statue[gb.joint_names.index("right_foot")] + jg_statue[gb.joint_names.index("left_foot")]) + np.array([0.0, 0.02, 0.04], np.float32)

    def make_row(V, F, col, tag: str):
        p_torso = render_clay_camera(V, F, col, chest_c, chest_c + np.array([0.22, 0.04, 1.32], np.float32), W=440, H=500)
        p_rh = render_clay_camera(V, F, col, rh_c, rh_c + np.array([-0.08, 0.30, 0.42], np.float32), W=440, H=250, fov_y=26.0)
        p_lh = render_clay_camera(V, F, col, lh_c, lh_c + np.array([0.08, 0.30, 0.42], np.float32), W=440, H=250, fov_y=26.0)
        cv2.putText(p_rh, "Right Hand", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 170), 1, cv2.LINE_AA)
        cv2.putText(p_lh, "Left Hand", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 170), 1, cv2.LINE_AA)
        p_hands = np.vstack([p_rh, p_lh])
        p_legs = render_clay_camera(V, F, col, legs_c, legs_c + np.array([0.0, 0.02, 1.85], np.float32), W=440, H=500)
        p_feet = render_clay_camera(V, F, col, feet_c, feet_c + np.array([0.15, 0.25, 0.95], np.float32), W=440, H=500)
        for im, lbl in [(p_torso, f"{tag}: Torso"), (p_hands, f"{tag}: Both Hands+Digits"), (p_legs, f"{tag}: Legs"), (p_feet, f"{tag}: Feet")]:
            cv2.putText(im, lbl, (10, 488 if im is p_hands else 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (130, 255, 160), 2, cv2.LINE_AA)
        return np.hstack([p_torso, p_hands, p_legs, p_feet])

    statue_grid = np.vstack([
        make_row(vg_statue, ext_faces, col_gnm, "GNM Body V4 (MHR->GNM)"),
        make_row(vm_statue, mhr_faces, col_mhr, "MHR Canonical Target"),
    ])
    statue_img = Image.fromarray(statue_grid)
    statue_img.save(args.out_dir / "mhr2gnm_statue_qa.jpg", quality=93)
    if args.qa_dir:
        statue_img.save(args.qa_dir / "mhr2gnm_statue_qa.jpg", quality=93)

    (args.out_dir / "mhr2gnm_metrics.json").write_text(json.dumps(metrics_summary, indent=2))
    print(f"=== MHR2GNM INFER COMPLETE [{args.char_name}] in {time.time()-t0:.1f}s! ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Separate Identity & Pose+Digit MHR -> GNM Body V4 Transfer System")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("build-correspondence")
    p_c.add_argument("--static-npz", type=Path, default=DEFAULT_STATIC_NPZ)
    p_c.add_argument("--mhr-pt", type=Path, default=DEFAULT_MHR_PT)
    p_c.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p_c.add_argument("--device", type=str, default="cuda:0")

    p_i = sub.add_parser("train-identity")
    p_i.add_argument("--static-npz", type=Path, default=DEFAULT_STATIC_NPZ)
    p_i.add_argument("--mhr-pt", type=Path, default=DEFAULT_MHR_PT)
    p_i.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p_i.add_argument("--batch-size", type=int, default=48)
    p_i.add_argument("--steps", type=int, default=1600)
    p_i.add_argument("--lr", type=float, default=1.2e-3)
    p_i.add_argument("--real-motion-npz", type=Path, nargs="*", default=None, help="Optional unlabeled MHR motion .npz files for domain-matched scale augmentation (default: 100% synthetic)")

    p_p = sub.add_parser("train-pose")
    p_p.add_argument("--static-npz", type=Path, default=DEFAULT_STATIC_NPZ)
    p_p.add_argument("--mhr-pt", type=Path, default=DEFAULT_MHR_PT)
    p_p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p_p.add_argument("--batch-size", type=int, default=48)
    p_p.add_argument("--steps", type=int, default=2400)
    p_p.add_argument("--lr", type=float, default=1.0e-3)
    p_p.add_argument("--real-motion-npz", type=Path, nargs="*", default=None, help="Optional unlabeled MHR motion .npz files for domain-matched pose augmentation (default: 100% synthetic)")

    p_inf = sub.add_parser("infer")
    p_inf.add_argument("--char-name", type=str, required=True)
    p_inf.add_argument("--rig-dirs", type=Path, nargs="+", required=True)
    p_inf.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    p_inf.add_argument("--out-dir", type=Path, required=True)
    p_inf.add_argument("--qa-dir", type=Path, default=None)
    p_inf.add_argument("--ref-canonical-npz", type=Path, default=None, help="Optional reference GNM canonical_rig.npz providing `head_to_body_perm`")
    p_inf.add_argument("--static-npz", type=Path, default=DEFAULT_STATIC_NPZ)
    p_inf.add_argument("--mhr-pt", type=Path, default=DEFAULT_MHR_PT)
    p_inf.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p_inf.add_argument("--device", type=str, default="cuda:0")
    p_inf.add_argument("--id-polish-steps", type=int, default=160)
    p_inf.add_argument("--pose-polish-steps", type=int, default=260)
    p_inf.add_argument("--hand-foot-sil-polish", action="store_true", help="Optional POSE-ONLY subtle multi-view silhouette polish strictly on bare hands & bare feet (canonical shape & torso 100% FROZEN)")

    args = p.parse_args()
    if args.cmd == "build-correspondence":
        cmd_build_correspondence(args)
    elif args.cmd == "train-identity":
        cmd_train_identity(args)
    elif args.cmd == "train-pose":
        cmd_train_pose(args)
    elif args.cmd == "infer":
        cmd_infer(args)


if __name__ == "__main__":
    main()
