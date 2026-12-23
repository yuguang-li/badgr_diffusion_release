"""Wrap angles and transform floor coordinates between camera and global frames."""

import numpy as np
import torch

from badgr.geometry.primitives import ORIGIN_POSE, Point2D, Pose


def to_range(val, r=(-45, 45)):
    """Wrap scalar, NumPy or Torch angles into the half-open interval [low, high)."""
    low, high = r
    span = high - low
    floor = torch.floor if torch.is_tensor(val) else np.floor
    result = val - floor((val - low) / span) * span
    # Scalar pose calculations can round just below the lower bound.
    if np.isscalar(val) and 0 < low - result < 256 * np.finfo(np.float32).eps:
        result += span
    return result


def _rotate_xy(points, radians):
    """Rotate NumPy or Torch points by angles broadcastable over the leading axes."""
    xp = torch if torch.is_tensor(points) else np
    s, c = xp.sin(radians), xp.cos(radians)
    x, y = points[..., 0], points[..., 1]
    return xp.stack((c * x - s * y, s * x + c * y), -1)


def global_xy_to_local(xy: Point2D, pose_origin: Pose) -> Point2D:
    """Express a global point in the coordinate frame of the supplied pose."""
    assert type(xy) is Point2D
    assert type(pose_origin) is Pose
    return Point2D(*global_xys_to_local_batch(np.array([xy]), pose_origin)[0])


def global_xys_to_local_batch(xys_in_arr: np.ndarray, pose_origin: Pose) -> np.ndarray:
    """Express rows of global XY coordinates in the supplied pose's local frame."""
    assert type(xys_in_arr) is np.ndarray
    assert xys_in_arr.ndim == 2
    assert type(pose_origin) is Pose
    return _rotate_xy(xys_in_arr - pose_origin.position, np.radians(pose_origin.rotation))


def global_xys_from_local_batch(xys_in_arr: np.ndarray, pose_origin: Pose) -> np.ndarray:
    """Transform local XY coordinates to the global frame of the floor."""
    assert type(xys_in_arr) is np.ndarray
    assert xys_in_arr.ndim == 2
    assert type(pose_origin) is Pose
    return _rotate_xy(xys_in_arr, np.radians(-pose_origin.rotation)) + pose_origin.position


def global_pose_to_local(pose_in: Pose, pose_origin: Pose) -> Pose:
    """Express a global pose relative to the supplied origin."""
    xy_out = global_xy_to_local(pose_in.position, pose_origin)
    rot_out = pose_in.rotation - pose_origin.rotation
    pose_out = Pose(xy_out, rot_out)
    return pose_out


def local_xy_to_global(xy: Point2D, pose_origin: Pose) -> Point2D:
    """Transform a local point into the global floor frame."""
    assert type(xy) is Point2D
    assert type(pose_origin) is Pose
    return Point2D(*global_xys_from_local_batch(np.array([xy]), pose_origin)[0])


def reverse_relative_pose(pose_in: Pose) -> Pose:
    """Return the inverse of a relative camera pose."""
    return global_pose_to_local(ORIGIN_POSE, pose_in)


def compute_manhattan_angle_tensor(angle, threshold=1):
    """Snap angles within the given threshold in degrees to multiples of 15 degrees."""
    diff_angle = to_range(angle, [-7.5, 7.5])
    angle_new = torch.floor((angle + 7.5) / 15) * 15
    return torch.where(torch.abs(diff_angle) < threshold, angle_new, angle)


def global_xys_to_local_tensor(xys_in_tensor: torch.Tensor, pano_pose_tensor: torch.Tensor) -> torch.Tensor:
    """Transform global points using a separate (x, y, sin, cos) pose for each point."""
    translated = xys_in_tensor - pano_pose_tensor[..., :2]
    radians = torch.arctan2(pano_pose_tensor[..., 2], pano_pose_tensor[..., 3])
    return _rotate_xy(translated, radians)


def global_xys_to_local_tensor_single_pose(xys_in_tensor: torch.Tensor, pano_pose_tensor: torch.Tensor) -> torch.Tensor:
    """Transform global points with a camera pose shared across the second dimension."""
    return global_xys_to_local_tensor(xys_in_tensor, pano_pose_tensor[:, None])


def local_xys_to_global_tensor(xys_in_tensor: torch.Tensor, pano_pose_tensor: torch.Tensor) -> torch.Tensor:
    """Transform panorama rays into floor coordinates with the panorama half-turn offset."""
    radians = torch.pi - torch.arctan2(pano_pose_tensor[..., 2], pano_pose_tensor[..., 3])
    return _rotate_xy(xys_in_tensor, radians) + pano_pose_tensor[..., :2]
