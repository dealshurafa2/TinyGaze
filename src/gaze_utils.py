"""Shared helpers for the CS4085 gaze project.

Dataset: MPIIFaceGaze.
  A. Bulling. MPIIFaceGaze. DaRUS, V1, 2023. https://doi.org/10.18419/DARUS-3240
  X. Zhang, Y. Sugano, M. Fritz, A. Bulling. "It's Written All Over Your Face:
  Full-Face Appearance-Based Gaze Estimation." CVPR Workshops (CVPRW), 2017.

Angle convention (same as the MPIIGaze / ETH-XGaze code):
  pitch = up/down angle, yaw = left/right angle, both in radians.
  A 3D gaze vector g = (x, y, z) in the normalized camera frame maps to
    pitch = asin(-y),  yaw = atan2(-x, -z)
"""
import numpy as np
import torch

PERSONS = [f"p{i:02d}" for i in range(15)]


# ---------------------------------------------------------------- angles
def vector_to_pitchyaw(v):
    """(N,3) unit-ish gaze vectors -> (N,2) [pitch, yaw] in radians."""
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    pitch = np.arcsin(-v[:, 1])
    yaw = np.arctan2(-v[:, 0], -v[:, 2])
    return np.stack([pitch, yaw], axis=1)


def pitchyaw_to_vector(py):
    """(N,2) [pitch, yaw] -> (N,3) unit vectors. Works for numpy or torch."""
    lib = torch if isinstance(py, torch.Tensor) else np
    p, y = py[:, 0], py[:, 1]
    x = -lib.cos(p) * lib.sin(y)
    yy = -lib.sin(p)
    z = -lib.cos(p) * lib.cos(y)
    return lib.stack([x, yy, z], 1)


def angular_error_deg(pred_py, true_py):
    """Angle in degrees between predicted and true gaze, per sample.
    This is the standard gaze metric: 0 = perfect."""
    if not isinstance(pred_py, torch.Tensor):
        pred_py, true_py = torch.as_tensor(pred_py), torch.as_tensor(true_py)
    a = pitchyaw_to_vector(pred_py.double())
    b = pitchyaw_to_vector(true_py.double())
    cos = (a * b).sum(1).clamp(-1.0, 1.0)  # both are unit vectors
    return torch.rad2deg(torch.acos(cos))


# ---------------------------------------------------------------- normalization
def normalize_face(img, camera_matrix, head_rvec, face_center, gaze_target,
                   focal_norm=960.0, distance_norm=600.0, out_size=224):
    """Data normalization of Zhang, Sugano & Bulling (ETRA 2018), as used for
    MPIIFaceGaze. It builds a virtual camera that
      - looks straight at the face center,
      - sits at a fixed distance (distance_norm mm),
      - has the head's x-axis horizontal (removes head roll),
    then warps the image into that camera and rotates the gaze label the same way.

    img: undistorted BGR image. camera_matrix: 3x3. head_rvec: Rodrigues (3,).
    face_center, gaze_target: 3D points in camera coords (mm).
    Returns (face_crop uint8 HxWx3, gaze_pitchyaw (2,), head_pitchyaw (2,)).

    The default (focal 960, distance 600, 224 px) is the common face setting;
    we pass a scaled focal so the crop comes out directly at out_size.
    """
    import cv2
    focal = focal_norm * out_size / 224.0
    cam_norm = np.array([[focal, 0, out_size / 2],
                         [0, focal, out_size / 2],
                         [0, 0, 1.0]])
    fc = face_center.reshape(3).astype(np.float64)
    dist = np.linalg.norm(fc)
    S = np.diag([1.0, 1.0, distance_norm / dist])   # scale: move camera to fixed distance

    hR = cv2.Rodrigues(head_rvec.reshape(3, 1).astype(np.float64))[0]
    forward = fc / dist                               # new z-axis: towards the face
    down = np.cross(forward, hR[:, 0]); down /= np.linalg.norm(down)
    right = np.cross(down, forward); right /= np.linalg.norm(right)
    R = np.stack([right, down, forward])              # rotation: real camera -> virtual camera

    W = cam_norm @ S @ R @ np.linalg.inv(camera_matrix)
    face = cv2.warpPerspective(img, W, (out_size, out_size))

    g = (gaze_target.reshape(3) - fc)
    g_n = R @ g                                       # rotate gaze (no scaling for directions)
    gaze_py = vector_to_pitchyaw(g_n[None])[0]

    hR_n = R @ hR                                     # head rotation in the virtual camera
    hvec = hR_n[:, 2]                                 # head's forward axis
    head_py = np.array([np.arcsin(hvec[1]), np.arctan2(hvec[0], hvec[2])])
    return face, gaze_py.astype(np.float32), head_py.astype(np.float32)


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
