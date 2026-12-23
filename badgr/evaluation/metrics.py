"""Measure camera pose and wall errors after floor plan alignment."""

import numpy as np
import torch

from badgr.evaluation.alignment import ransac_2d_points_with_matches
from badgr.geometry.transforms import to_range


def compute_camera_and_floorplan_errors(
    x_pred, x_gt, kwargs, n_max_vertex=100, remove_doors=True, *, include_front_door=False
):
    """Measure translation and wall errors, returning None if alignment fails.

    The benchmark fits separate rigid transforms to cameras and vertices.
    Only the fitted translations are subtracted for the distance metrics.
    """
    camera_rotations = kwargs['poses_global'][:, 2:]
    num_cameras = int(kwargs['n_panos'])
    if 'is_row_gt' in kwargs:
        is_row_gt = kwargs['is_row_gt']
        scale = kwargs['scale']
    else:
        is_row_gt = torch.zeros((1, 330, 1), dtype=torch.float64)
        scale = 1.25

    camera_rows = slice(n_max_vertex, n_max_vertex + num_cameras)
    predicted_poses = np.concatenate((x_pred[camera_rows], camera_rotations[:num_cameras]), 1)
    reference_poses = np.concatenate((x_gt[camera_rows], camera_rotations[:num_cameras]), 1)
    num_iterations = 1000

    camera_alignment = ransac_2d_points_with_matches(
        predicted_poses[:, :2],
        reference_poses[:, :2],
        [(i, i) for i in range(num_cameras)],
        num_iterations,
        keep_scale_fixed=True,
        inlier_distance_threshold=0.2 / float(scale),
    )
    if camera_alignment['rotation'] is None:
        return None

    shifted_cameras = predicted_poses[:, :2] - camera_alignment['translation']
    camera_offsets = shifted_cameras - reference_poses[:, :2]
    camera_errors = np.linalg.norm(camera_offsets, axis=1)
    if np.sum(camera_errors > 1) > 2:
        return None

    reference_angles = np.degrees(
        np.arctan2(-kwargs['poses_global'][:num_cameras, 2], kwargs['poses_global'][:num_cameras, 3])
    )
    if 'poses_global_pred' in kwargs:
        predicted_angles = np.degrees(
            np.arctan2(
                -kwargs['poses_global_pred'][:num_cameras, 2],
                kwargs['poses_global_pred'][:num_cameras, 3],
            )
        )
        rotation_errors = np.abs(to_range(reference_angles - predicted_angles, [-180, 180]))
    else:
        rotation_errors = torch.zeros_like(reference_angles)

    if remove_doors:
        room_types = np.where(kwargs['room_types'].numpy())[1]
        excluded = (12, 13, 14) if include_front_door else (11, 12, 13, 14)
        included_rows = np.flatnonzero(~np.isin(room_types, excluded))
        num_vertices = len(included_rows)
        predicted_vertices = x_pred[included_rows]
        reference_vertices = x_gt[included_rows]
    else:
        num_vertices = np.sum(np.any(~np.isnan(kwargs['isample_xy'].numpy()), axis=1))
        predicted_vertices = x_pred[:num_vertices]
        reference_vertices = x_gt[:num_vertices]

    vertex_alignment = ransac_2d_points_with_matches(
        predicted_vertices,
        reference_vertices,
        [(i, i) for i in range(num_vertices)],
        num_iterations,
        keep_scale_fixed=True,
        inlier_distance_threshold=0.1 / float(scale),
    )
    vertex_rotation = vertex_alignment['rotation']
    if vertex_rotation is None:
        return None
    rotation_radians = np.arctan2(-vertex_rotation[0, 1], vertex_rotation[0, 0])
    shifted_xy = x_pred[:, :2] - vertex_alignment['translation']

    wall_rows = included_rows if remove_doors else slice(len(shifted_xy))

    def wall_endpoints(coordinates):
        starts = torch.index_select(torch.tensor(coordinates), 0, kwargs['connections'][:, 0].int())
        ends = torch.index_select(starts, 0, kwargs['connections'][:, 1].int())
        return starts[wall_rows], ends[wall_rows]

    starts, ends = wall_endpoints(shifted_xy)
    reference_starts, reference_ends = wall_endpoints(x_gt[:, :2])
    midpoints = (starts + ends) / 2
    reference_midpoints = (reference_starts + reference_ends) / 2
    directions = torch.nn.functional.normalize(ends - starts)
    normals = torch.matmul(directions.to(torch.float32), torch.tensor([[0.0, 1.0], [-1.0, 0.0]]))

    # A set is_row_gt flag marks a wall with no visible observation.
    invisible = is_row_gt[0, wall_rows, 0].int()
    visible_rows = torch.where(1 - invisible)[0]
    invisible_rows = torch.where(invisible)[0]
    distances = torch.sum((midpoints - reference_midpoints) * normals, 1)
    visible_errors = torch.abs(distances[visible_rows]).numpy()
    invisible_errors = torch.abs(distances[invisible_rows]).numpy()

    shifted_xy = shifted_xy[wall_rows]
    vertex_offsets = shifted_xy - reference_vertices[:, :2]
    vertex_errors = np.linalg.norm(vertex_offsets, axis=1)
    if np.sum(vertex_errors > 1) > 2:
        return None

    return {
        'fp_degs': rotation_radians,
        'fp_dist': vertex_errors,
        'fp_dist_vis': visible_errors,
        'fp_dist_invis': invisible_errors,
        'fp_scale': camera_alignment['scale'],
        'pose_degs': rotation_errors,
        'pose_dist': camera_errors,
        'pose_scale': vertex_alignment['scale'],
        'invis_ratio': len(invisible_rows) / (len(visible_rows) + len(invisible_rows)),
    }
