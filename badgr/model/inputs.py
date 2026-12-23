"""Build model tensors from floor plans and decode their polygon metadata."""

import numpy as np
import torch

from badgr.data.floorplan_io import CAPACITY, validate
from badgr.geometry.vertex_constraints import build_vertex_constraints


def model_inputs(floor, dataset, *, use_ba=True, capacity=None):
    """Build padded XY coordinates and conditioning tensors for one floor.

    Camera rows follow the full vertex capacity, including padding. Only bundle
    adjustment needs wall connections and panorama observations.
    """
    validate(floor, dataset, use_ba=use_ba)
    max_vertices, max_cameras, index_size = capacity or CAPACITY[dataset]
    num_rows = max_vertices + max_cameras
    vertices = floor["vertices_init"]
    translations = floor["camera_translations_init"]
    num_vertices, num_cameras = len(vertices), len(translations)
    vertex_counts = floor["polygon_vertex_counts"]
    polygon_indices = np.repeat(np.arange(len(vertex_counts)), vertex_counts)
    vertex_rows = np.arange(num_vertices)
    polygon_starts = vertex_counts.cumsum() - vertex_counts
    corner_indices = vertex_rows - polygon_starts[polygon_indices]
    previous_vertices, free_xy, shared_xy, previous_vectors = build_vertex_constraints(
        vertex_counts, num_rows, angles=floor["wall_angles_deg"]
    )
    camera_rows = slice(max_vertices, max_vertices + num_cameras)
    free_xy[camera_rows] = 1
    masks = {}
    active_rows = np.r_[vertex_rows, max_vertices + np.arange(num_cameras)]
    for key in ("gen_mask", "self_mask", "door_mask"):
        mask = np.ones((num_rows, num_rows), dtype=bool)
        mask[np.ix_(active_rows, active_rows)] = False
        if key == "self_mask":
            mask[:num_vertices, :num_vertices] = polygon_indices[:, None] != polygon_indices
        elif key == "door_mask":
            mask[:num_vertices, :num_vertices] = ~floor["polygon_adjacency"][
                np.ix_(polygon_indices, polygon_indices)
            ]
        masks[key] = mask

    def one_hot(indices, width, offset=0):
        values = np.zeros((num_rows, width))
        values[offset + np.arange(len(indices)), indices] = 1
        return values

    def pad(array, fill=0):
        return np.pad(array, ((0, max_cameras - num_cameras), (0, 0)), constant_values=fill)

    rotations = np.zeros((num_rows, 2))
    rotations[camera_rows] = floor["camera_rotations"]
    start = np.zeros((num_rows, 2))
    start[:num_vertices] = vertices
    start[camera_rows] = translations
    wall_params = np.zeros((max_vertices, 2))
    wall_params[:num_vertices, 0] = floor["wall_angles_deg"]
    conditions = dict(
        **masks,
        wall_params=wall_params,
        room_types=one_hot(floor["polygon_classes"][polygon_indices], 25),
        room_indices=one_hot(polygon_indices + 1, index_size),  # ID 0 is reserved for padding.
        corner_indices=one_hot(corner_indices, index_size),
        isample_xy=shared_xy,
        is_new_xy=free_xy,
        pano_indices=one_hot(np.arange(num_cameras), max_cameras, max_vertices),
        pano_rotations=rotations,
    )
    if use_ba:
        connections = np.zeros((num_rows, 2), dtype=np.int64)
        connections[:num_vertices, 0] = vertex_rows
        connections[previous_vertices, 1] = vertex_rows
        intersections = np.zeros((max_vertices, 2), dtype=np.int64)
        intersections[:num_vertices] = np.stack([previous_vertices, vertex_rows], 1)
        padded_poses = pad(np.column_stack((translations, floor["camera_rotations"])))
        padded_poses[num_cameras:, 2:] = floor["camera_rotations"][0]
        conditions.update(
            connections=connections,
            i_intersections=intersections,
            poses_global=padded_poses,
            z_cam=np.pad(
                floor["camera_heights"],
                (0, max_cameras - num_cameras),
                constant_values=floor["camera_heights"][0],
            )[:, None],
            n_panos=num_cameras,
            depth_1d_obs_noisy=pad(floor["floor_boundary_rows"], -1),
            isem_layer_1d_noisy=pad(floor["column_to_wall"].clip(min=0)),
            is_row_valid_all_noisy=pad(floor["valid_mask"].astype(np.int32)),
        )
    if max_vertices == CAPACITY["zind"][0]:
        conditions["vecs_prev"] = previous_vectors
    return torch.from_numpy(start.T.copy()), {
        key: torch.as_tensor(value) for key, value in conditions.items()
    }


def decode_polygons(room_indices, room_types):
    """Recover polygon IDs, classes, vertex counts and starts from one-hot vertices."""
    polygon_ids, vertex_counts = room_indices.argmax(1).unique_consecutive(return_counts=True)
    starts = vertex_counts.cumsum(0) - vertex_counts
    polygon_classes = room_types[starts].argmax(1)
    return polygon_ids, polygon_classes, vertex_counts, starts
