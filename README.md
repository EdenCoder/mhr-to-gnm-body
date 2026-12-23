# MHR → Google GNM Body V4: Separate Identity & SO(3)-Equivariant Pose+Digit Transfer

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-blue.svg)](https://github.com/EdenCoder/mhr-to-gnm-body/releases/tag/v1.0.0)

Zero-shot neural retargeting from **Meta Momentum Human Rig (MHR)** `(shape_45, scale_74, pose_130)` to **native Google GNM Body V4** `(z_skel_61, id_body_100, id_hand_8, rotations_64x3, translation_3)` with **strictly decoupled identity and pose**, **full 30-phalanx hand & digit articulation**, and **zero canonical vertex offsets** (`delta_v_canon = 0`).

All three released checkpoints were trained on **100% synthetic randomly sampled MHR/GNM bodies and poses**—requiring zero real human subject datasets—and run zero-shot inference in **~5 ms on a single GPU**.

---

## Architecture Overview

Rather than entangling shape and pose inside a single regressor or compensating for rig mismatches with per-vertex canonical displacements (`delta_v_canon`), this system cleanly factorizes the transfer into two specialized neural networks bridged by a part-aware dense barycentric correspondence map:

```text
MHR (shape_45, scale_74, rest_bone_lengths_52) [171-D, pose-invariant]
   │
   ▼
MHR2GNMIdentityNet (6-block ResMLP, hidden=512)
   ├──► z_skel  (61)   ─┐
   ├──► id_body (100)  ─┼──► Native GNM Body V4 Bind Pose (37,105 verts, ΔV_canon = 0)
   └──► id_hand (8)    ─┘

MHR (pose_130, posed_skeleton_127) + z_skel
   │
   ├──► Root-Local Body Features [296-D] ──► BodyPoseHead (6-block ResMLP) + Exact Closed-Form SO(3) Root
   │                                           └──► 22 body/limb/wrist rotations + SO(3)-equivariant root Δt
   ├──► Wrist-Local Right Hand  [252-D] ──► RightHandDigitHead (5-block ResMLP) ──► 15 right-hand phalanx rotations
   └──► Wrist-Local Left Hand   [252-D] ──► LeftHandDigitHead  (5-block ResMLP) ──► 15 left-hand phalanx rotations
                                               │
                                               ▼
                                  Native GNM Body V4 (64×3 axis-angle + 3D translation)
```

### Why Separate Identity & Pose Networks?
1. **Zero Pose Leakage into Identity:** `MHR2GNMIdentityNet` sees only pose-invariant canonical MHR parameters (`shape_45`, `scale_74`, and 52 canonical rest bone lengths). The resulting GNM canonical body stays anatomically smooth and bilaterally symmetric regardless of motion.
2. **Exact 360° SO(3) Equivariance:** `MHR2GNMPoseNet` transforms all body joint positions and orientations into the MHR root-local frame, predicts local root residual rotation `R_hips_delta`, and composes global root orientation in closed form (`R_hips_world = R_glob @ R_hips_delta`), with root translation residual rotated by `R_glob`. Generalizes seamlessly across arbitrary 360° yaw, pitch, and roll.
3. **Sub-Millimeter Hand & Finger Precision:** Both `LeftHandDigitHead` and `RightHandDigitHead` operate strictly in **wrist-local, palm-length-normalized coordinates**, decoupling 30-joint finger articulation from arm length, shoulder pose, and world orientation.
4. **Native Parametrics (`delta_v_canon = 0`):** Every output lies strictly inside GNM Body V4's native linear identity & twist-rig LBS manifold, ensuring clean skinning, procedural forearm/thigh twist, and direct compatibility with GNM facial expressions.

---

## Key Engineering Discoveries

Bridging MHR (18,439 vertices, 127 joints) and Google GNM Body V4 (37,105 vertices, 64 control joints + procedural twist rig) uncovered four critical anatomical and mathematical pitfalls that are explicitly resolved in this codebase:

1. **Bilateral Symmetry Structure of GNM `id_body` PCA Modes (`0..7` vs `8..99`):**
   - Measuring mirror-symmetry ratios across GNM Body V4's 100 `vertex_identity_basis` body modes reveals that the leading modes (`0..7`) are predominantly bilaterally symmetric, whereas higher-index modes (`8..99`) contain substantial left/right asymmetric variance.
   - Naive L2 regularization allows asymmetric modes to overfit slight pose/correspondence differences, causing lopsided torsos or chest lumps. We compute per-mode mirror asymmetry `body_mode_asym` directly from the template basis and apply an asymmetry- and frequency-weighted spectral prior `w_k = (1 + 3.5 * asym_k) * (1 + (k / 16)^2)` alongside a hard mirror-symmetry loss and uniform mesh Laplacian smoothness on the canonical bind pose.
2. **`spine_1..3` Rig Placement Offset (~107 mm) Between MHR and GNM Body V4:**
   - Although total `hips → neck` torso length aligns cleanly between MHR and GNM Body V4, GNM places internal spine joints (`spine_1`, `spine_2`, `spine_3`) roughly **~107 mm lower** along the vertebral column than MHR's `c_spine1..3`.
   - Directly penalizing 3D joint distance between `spine_1..3` and `c_spine1..3` severely distorts torso proportions and causes vertebral windup. Instead, `spine_1..3` are intentionally excluded from direct 3D position matching; torso shape and bend are driven by the dense barycentric torso surface, the overall `hips → neck → head` vector, and smooth inter-vertebral sharing with anti-windup regularization.
3. **Bone-Aligned Local `Z` Twist Regularization (Zero Neck Pinching & Candy-Wrapper Fingers):**
   - GNM Body V4 expresses every joint's local rotation in its `bone_aligned_template_joint_orientations` frame where local axis **`Z` (index 2)** is the longitudinal bone axis.
   - Unconstrained 3-DoF rotation supervision can satisfy 3D joint positions while introducing unphysical axial twist—causing neck pinching (opposite-sign neck/head counter-twist) and "candy-wrapper" sausage twist on finger phalanges.
   - Explicitly regularizing local-`Z` axial twist on all 30 finger joints (`finger_all_j`), PIP/DIP off-hinge splay (`local X`), elbow/knee axial twist, and opposite-sign neck/head counter-twist keeps mean finger axial twist **< 0.2°** on synthetic poses and **< 1°** zero-shot on unseen subjects.
4. **Exact 1-to-1 Thumb Joint Correspondence:**
   - MHR defines five thumb joints (`thumb0`, `thumb1`, `thumb2`, `thumb3`, `thumb_null`) where `thumb0` and `thumb1` sit near the CMC base, whereas GNM Body V4 defines four (`thumb_1`, `thumb_2`, `thumb_3`, `thumb_4`).
   - Naive sequential indexing (`thumb0..3`) shifts every thumb phalanx by one joint and breaks opposable thumb poses. The true 1-to-1 anatomical mapping is:
     ```text
     GNM thumb_1  <-->  MHR thumb0      (CMC base)
     GNM thumb_2  <-->  MHR thumb2      (MCP)
     GNM thumb_3  <-->  MHR thumb3      (IP)
     GNM thumb_4  <-->  MHR thumb_null  (thumb tip)
     ```

---

## 3-Stage Training Methodology (100% Synthetic)

All models are trained purely from synthetic samples drawn from MHR's parametric shape, scale, and pose spaces—no real human captures, scans, or images are required.

### Stage 1: Part-Aware NRICP Dense Barycentric Correspondence (`build-correspondence`)
- Optimizes a single static neutral pose `mhr_apose_130` aligning the MHR neutral template (`shape=0, scale=0`) to GNM Body V4's canonical A-pose bind pose.
- Partitions both meshes into **23 non-overlapping anatomical regions** (torso, upper arms, forearms, palms, **all 10 individual fingers**, thighs, calves, feet) via control-joint skinning weights, preventing cross-finger or left/right leg leakage.
- Runs temporary smooth Laplacian non-rigid registration (discarded immediately after projection) followed by exact Ericson closest-point-on-triangle projection across all **19,284 exterior non-head GNM vertices**.
- **Resulting template alignment:** **`0.42 mm` overall median error**, with **`0.13–0.21 mm` median error across all 10 individual fingers** (`checkpoints/mhr_gnm_correspondence.npz`).

### Stage 2: Pure Identity Network — `MHR2GNMIdentityNet` (`train-identity`)
- **Setup:** 4-GPU DDP, effective batch size `B_eff = 192` (`48/GPU`), **1,600 steps = 307,200 synthetic identities**, AdamW (`lr=1.2e-3`, cosine decay).
- **Input (171-D):** `shape_45` + `scale_74` + 52 normalized canonical MHR rest bone lengths.
- **Output:** GNM `z_skel` (61), `id_body` (100), `id_hand` (8), initialized to zero so training starts at the clean GNM neutral template.
- **Auxiliary Rest-Posture Absorber:** A tiny training-only MLP absorbs MHR's small (~2–5°) shape-induced rest posture shift so zero pose leaks into `z_skel`/`id_body`; it is discarded at inference.
- **Losses:** Dense barycentric surface L2+L1 (19,284 verts), surface normal alignment, 52 canonical bone lengths & anatomical joints, hard bilateral mirror symmetry, uniform mesh Laplacian smoothness, and asymmetry-weighted spectral PCA priors.

### Stage 3: SO(3)-Equivariant Pose + 30-Digit Network — `MHR2GNMPoseNet` (`train-pose`)
- **Setup:** 4-GPU DDP, effective batch size `B_eff = 192` (`48/GPU`), **2,400 steps = 460,800 diverse synthetic body+hand poses** across randomly sampled synthetic identities (with frozen `MHR2GNMIdentityNet`), AdamW (`lr=1.0e-3`, cosine decay).
- **Sampling Diversity:** Full 360° root yaw, wide arm/shoulder/elbow/leg articulation, and rich hand gestures mixing open/splayed hands, correlated fist curls, and independent per-digit articulation (pointing, pinching, peace signs, thumb opposition).
- **Losses:** Global dense barycentric surface loss, **wrist-local dense hand+digit vertex loss**, 3D joint & fingertip positions, **52 unit bone-direction cosine losses** (limbs, palm pronation/supination frame, and all 30 finger phalanges), and biomechanical local-`Z` twist & spine anti-windup priors.

---

## Benchmarks

Evaluated purely **zero-shot** (no test-time optimization, `delta_v_canon = 0`):

| Metric | Zero-Shot Performance |
| :--- | :--- |
| Dense Correspondence Template Error (Overall) | `0.42 mm` median |
| Dense Correspondence Template Error (All 10 Fingers) | `0.13–0.21 mm` median |
| Body Surface Chamfer (Synthetic & Unseen Cross-Subject) | `~8–9 mm` median |
| Finger / Digit Surface Chamfer (All 10 Fingers) | `~1.9–2.2 mm` median |
| Mean Finger Bone-Axis (`Z`) Twist | `< 0.2°` (synthetic) / `< 1.0°` (unseen subjects) |
| Inference Latency (Identity + 121-Frame Pose+Digits, GPU) | `~5 ms` |

---

## Pretrained Checkpoints

All three checkpoints are included directly in [`checkpoints/`](checkpoints/) and also attached to GitHub Release **[`v1.0.0`](https://github.com/EdenCoder/mhr-to-gnm-body/releases/tag/v1.0.0)**:

| File | Size | Description |
| :--- | ---: | :--- |
| `checkpoints/mhr_gnm_correspondence.npz` | 375 KB | Part-aware dense barycentric correspondence (19,284 exterior body+hand+foot verts) + `mhr_apose_130` |
| `checkpoints/mhr2gnm_identity.pt` | 14.5 MB | `MHR2GNMIdentityNet` weights (`in_dim=171, hidden=512, n_blocks=6`) |
| `checkpoints/mhr2gnm_pose.pt` | 26.6 MB | `MHR2GNMPoseNet` weights (`body_in_dim=296, hand_in_dim=252`) + `R_mhr_root_rest` |

Direct download via `curl`:

```bash
mkdir -p checkpoints
BASE="https://github.com/EdenCoder/mhr-to-gnm-body/releases/download/v1.0.0"
curl -L "$BASE/mhr_gnm_correspondence.npz" -o checkpoints/mhr_gnm_correspondence.npz
curl -L "$BASE/mhr2gnm_identity.pt"        -o checkpoints/mhr2gnm_identity.pt
curl -L "$BASE/mhr2gnm_pose.pt"            -o checkpoints/mhr2gnm_pose.pt
```

> **Note on Base Parametric Assets:** This repository distributes only our neural transfer code and transfer model weights. To run training or inference, obtain the underlying parametric body models separately under their respective licenses and place them in `./assets/` (or pass `--mhr-pt` and `--static-npz`):
> - `./assets/mhr_model.pt` — Meta MHR TorchScript model
> - `./assets/gnm_body_v4_static.npz` — Google GNM Body V4 static rig parameters

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/EdenCoder/mhr-to-gnm-body.git
cd mhr-to-gnm-body
pip install -r requirements.txt
```

### 2. Standalone Zero-Shot Inference (~5 ms)

Given any `.npz` file containing MHR parameters (`shape` of shape `(45,)` and `mhr_params` of shape `(T, 204)`, or `pose_130` `(T, 130)` + `scale_74` `(74,)`):

```bash
python3 src/zeroshot_infer.py \
  --input-npz /path/to/mhr_sequence.npz \
  --output-npz ./outputs/gnm_transfer.npz \
  --static-npz ./assets/gnm_body_v4_static.npz \
  --mhr-pt ./assets/mhr_model.pt \
  --model-dir ./checkpoints
```

Or use the Python API directly:

```python
import numpy as np
import torch
from src.gnm_body_torch import GNMBodyV4Torch
from src.mhr_to_gnm_model import MHR2GNMIdentityNet, MHR2GNMPoseNet, get_mhr_joint_names
from src.zeroshot_infer import transfer_mhr_to_gnm_zeroshot

device = torch.device("cuda:0")
gb = GNMBodyV4Torch("./assets/gnm_body_v4_static.npz", device)
mhr = torch.jit.load("./assets/mhr_model.pt", map_location=device).eval()
mhr_j_dict = {n: i for i, n in enumerate(get_mhr_joint_names(mhr))}

corr = np.load("./checkpoints/mhr_gnm_correspondence.npz", allow_pickle=False)
mhr_apose_130 = torch.from_numpy(corr["mhr_apose_130"]).to(device)

id_ck = torch.load("./checkpoints/mhr2gnm_identity.pt", map_location=device, weights_only=True)
id_net = MHR2GNMIdentityNet(id_ck["in_dim"], id_ck["hidden"], id_ck["n_blocks"]).to(device).eval()
id_net.load_state_dict(id_ck["state_dict"])

p_ck = torch.load("./checkpoints/mhr2gnm_pose.pt", map_location=device, weights_only=True)
pose_net = MHR2GNMPoseNet(p_ck["body_in_dim"], p_ck["hand_in_dim"], gb.joint_names).to(device).eval()
pose_net.load_state_dict(p_ck["state_dict"])

out = transfer_mhr_to_gnm_zeroshot(
    shape_45, pose_130, scale_74,
    gb, mhr, id_net, pose_net, mhr_apose_130, p_ck["R_mhr_root_rest"].to(device), mhr_j_dict
)
# out["gnm_body_identity"], out["gnm_body_rotations"], out["gnm_body_translation"], out["verts_posed"]
```

---

## Training From Scratch (Reproducible 3-Stage Pipeline)

All three stages run cleanly on 100% synthetic data:

```bash
# Stage 1: Build part-aware dense barycentric correspondence (~1 min on 1 GPU)
python3 src/mhr_to_gnm_model.py build-correspondence \
  --static-npz ./assets/gnm_body_v4_static.npz \
  --mhr-pt ./assets/mhr_model.pt \
  --model-dir ./checkpoints \
  --device cuda:0

# Stage 2: Train MHR2GNMIdentityNet (4-GPU DDP, B_eff=192, 1,600 steps = 307,200 synthetic identities)
torchrun --nproc_per_node=4 src/mhr_to_gnm_model.py train-identity \
  --static-npz ./assets/gnm_body_v4_static.npz \
  --mhr-pt ./assets/mhr_model.pt \
  --model-dir ./checkpoints \
  --batch-size 48 \
  --steps 1600 \
  --lr 1.2e-3

# Stage 3: Train SO(3)-Equivariant MHR2GNMPoseNet (4-GPU DDP, B_eff=192, 2,400 steps = 460,800 synthetic poses)
torchrun --nproc_per_node=4 src/mhr_to_gnm_model.py train-pose \
  --static-npz ./assets/gnm_body_v4_static.npz \
  --mhr-pt ./assets/mhr_model.pt \
  --model-dir ./checkpoints \
  --batch-size 48 \
  --steps 2400 \
  --lr 1.0e-3
```

*(Single-GPU training is also supported by invoking `python3 src/mhr_to_gnm_model.py ...` directly without `torchrun`.)*

---

## Repository Layout

```text
mhr-to-gnm-body/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── checkpoints/
│   ├── mhr_gnm_correspondence.npz   # Part-aware barycentric correspondence & MHR A-pose
│   ├── mhr2gnm_identity.pt          # Pure IdentityNet checkpoint
│   └── mhr2gnm_pose.pt              # SO(3)-equivariant PoseNet + 30-digit heads checkpoint
└── src/
    ├── __init__.py                  # Package exports
    ├── gnm_body_torch.py            # Standalone differentiable PyTorch GNM Body V4 + SO(3) math
    ├── mhr_to_gnm_model.py          # Full 3-stage training + multi-view polish & QA pipeline
    ├── mhr_to_gnm_exact.py          # CLI alias for mhr_to_gnm_model.py
    └── zeroshot_infer.py            # Minimal standalone zero-shot inference CLI & Python API
```

---

## License

This repository's code and trained neural transfer checkpoints are released under the [MIT License](LICENSE). Third-party body models (Meta MHR, Google GNM Body V4) remain subject to their respective licenses.
