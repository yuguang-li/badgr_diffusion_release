"""Perturb wall positions independently for each simulated camera view."""

import numpy as np
import torch

from badgr.geometry.panorama import v_to_depths
from badgr.geometry.transforms import to_range
from badgr.geometry.walls import generate_wall_params_tensor, intersect_walls_batch


def perturb_walls_per_view(
    lines, wall_ids, wall_groups, junctions, floor_rows, segment_indices, poses, n_panos,
    *, noise_ratio=0.1, noise_mean=0.0, noise_std=0.016, depth_thresh=4.0,
):
    """Perturb nearby visible walls and return the new segments and per-view displacements."""
    segments = lines.flatten(0, 1)
    params = generate_wall_params_tensor(segments[..., :2], segments[..., 2:])
    params = params.unflatten(0, lines.shape[:2]).cpu().numpy()

    # Only the per-view wall selection and random offsets use NumPy.
    nearby = (v_to_depths(floor_rows, 1.0) < depth_thresh).cpu().numpy()
    visible = segment_indices.cpu().numpy()
    ids = wall_ids.cpu().numpy()
    groups = wall_groups.int().cpu().numpy()
    starts = lines[..., :2].cpu().numpy()
    cameras = poses[..., :2].cpu().numpy()

    movement_info = []
    new_params_all = params.copy()
    for batch_index, count in enumerate(n_panos.tolist()):
        movement_info.append([])
        for camera_index in range(count):
            view = (batch_index, camera_index)
            visible_segments = np.unique(visible[view][nearby[view]])
            visible_segments = visible_segments[visible_segments != -1]
            offsets = np.random.normal(noise_mean * 5.0, noise_std * 5.0, visible_segments.shape)
            offsets *= np.random.uniform(0, 1, visible_segments.shape) < noise_ratio
            moved = offsets != 0
            movement = np.column_stack((ids[view][visible_segments[moved]], offsets[moved]))
            new_params_all[view] = shift_walls(
                starts[view], params[view], movement, groups[batch_index], cameras[view]
            )
            movement_info[batch_index].append(movement)
    new_params = torch.as_tensor(new_params_all, device=lines.device)
    return compute_line_endpoints(new_params, junctions, lines), movement_info


def shift_walls(starts, params, movement_info, wall_groups, camera_xy):
    """Apply wall offsets, moving aligned segments together for large outward shifts."""
    wall_to_group = {
        int(member): index
        for index, group in enumerate(wall_groups)
        for member in group if member != -1
    }

    movement_info_all = []
    for [wall_index, delta] in movement_info:
        wall_id = int(wall_index)
        if wall_id not in wall_to_group:
            movement_info_all.append([wall_id, delta])
            continue
        degree = params[wall_id][0]
        outward = is_pushing_outward(starts[wall_id], degree, delta, camera_xy)
        # Only outward pushes greater than half the wall thickness move the whole group.
        if not outward or abs(delta) < 0.004:
            movement_info_all.append([wall_id, delta])
            continue
        group_id = wall_to_group[wall_id]
        for member in wall_groups[group_id]:
            if member == -1:
                continue
            if abs(to_range(params[member][0] - degree, [-180, 180])) < 1e-4:
                movement_info_all.append([member, delta])
                continue
            movement_info_all.append([member, -delta])

    new_params = params.copy()
    for item in movement_info_all:
        new_params[item[0], 1] += item[1]

    return new_params


def is_pushing_outward(pt, degree, delta, camera_xy):
    """Check whether the requested displacement moves the wall away from the camera."""
    vec_cam = pt - camera_xy
    rad_push = np.deg2rad(degree + 90 * np.sign(delta))
    vec_push = np.array([np.sin(rad_push), np.cos(rad_push)])
    if np.linalg.norm(vec_cam) == 0:
        return True
    return np.sum(vec_cam * vec_push) / np.linalg.norm(vec_cam) > 0


def compute_line_endpoints(wall_params, junctions, lines):
    """Reconstruct both endpoints, retaining the originals at undefined intersections."""
    batch, views, n_lines, _ = wall_params.shape
    pairs = junctions[:, None].expand(-1, views, -1, -1, -1).reshape(batch * views, 2 * n_lines, 2)
    active = lines.ne(0).any(dim=-1).reshape(batch * views, n_lines)
    endpoints, valid = intersect_walls_batch(wall_params.reshape(batch * views, n_lines, 2), pairs, active)
    original = lines.reshape(batch * views, 2 * n_lines, 2)
    return torch.where(valid.bool().unsqueeze(-1), endpoints, original).reshape_as(lines)
