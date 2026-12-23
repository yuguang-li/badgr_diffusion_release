"""Encode room vertices, camera slots, attention masks and coordinate constraints."""

import numpy as np
import torch
from shapely.geometry import Point, Polygon

from badgr.geometry.vertex_constraints import build_vertex_constraints


def encode_room_vertices(vertices, room_type, room_id, first_vertex, max_corners, max_rooms):
    """Pack a polygon into cache rows with one-based room IDs and zero-based corners.

    The final two columns connect each vertex to the next within this polygon,
    using vertex indices relative to the start of the floor.
    """
    num_vertices = len(vertices)
    room_types = np.repeat(np.eye(25)[[room_type]], num_vertices, axis=0)
    corner_indices = np.eye(max_corners)[np.arange(num_vertices)]
    room_indices = np.repeat(np.eye(max_rooms)[[room_id]], num_vertices, axis=0)
    active = np.ones((num_vertices, 1))
    rows = first_vertex + np.arange(num_vertices)
    connections = np.column_stack((rows, np.roll(rows, -1)))
    return np.concatenate((vertices, room_types, corner_indices, room_indices, active, connections), axis=1)


def encode_layout(rooms, edges, max_vertices, max_corners, max_rooms):
    """Pack (vertices, type, ...) records and build the three boolean attention masks.

    Edges are undirected pairs or signed RPLAN triples. Only positive triples
    connect rooms. Return None for empty floors or floors that exceed capacity.
    """
    count = sum(len(room[0]) for room in rooms)
    if not 0 < count <= max_vertices:
        return None

    blocks = []
    spans = []
    start = 0
    for room_id, room in enumerate(rooms, start=1):
        vertices, room_type = room[:2]
        blocks.append(encode_room_vertices(vertices, room_type, room_id, start, max_corners, max_rooms))
        spans.append(slice(start, start + len(vertices)))
        start += len(vertices)
    layout = np.pad(np.concatenate(blocks), ((0, max_vertices - count), (0, 0)))

    gen_mask = np.ones((max_vertices, max_vertices), dtype=bool)
    self_mask = np.ones_like(gen_mask)
    door_mask = np.ones_like(gen_mask)
    gen_mask[:count, :count] = False
    for span in spans:
        self_mask[span, span] = False
    for edge in edges:
        if len(edge) == 3 and edge[1] != 1:
            continue
        i, j = edge[0], edge[-1]
        # The source graph can include polygons discarded during preprocessing.
        if i == j or not (0 <= i < len(spans) and 0 <= j < len(spans)):
            continue
        door_mask[spans[i], spans[j]] = False
        door_mask[spans[j], spans[i]] = False
    return layout, door_mask, self_mask, gen_mask


def layout_fields(layout, max_corners, max_rooms):
    """Read the conditioning columns from a padded NumPy or Torch layout."""
    type_start = 2  # XY coordinates occupy the first two columns.
    corner_start = type_start + 25
    room_start = corner_start + max_corners
    active_column = room_start + max_rooms
    return {
        'room_types': layout[:, type_start:corner_start],
        'corner_indices': layout[:, corner_start:room_start],
        'room_indices': layout[:, room_start:active_column],
        'src_key_padding_mask': 1 - layout[:, active_column],
        'connections': layout[:, active_column + 1:active_column + 3],
    }


def pad_layout_for_cameras(arr, cond, n_max_pano=15):
    """Append camera slots and extend the layout features and attention masks in place."""
    row_padding = ((0, n_max_pano), (0, 0))
    arr = np.pad(arr, row_padding)
    for key in ('door_mask', 'self_mask', 'gen_mask'):
        cond[key] = np.pad(cond[key], ((0, n_max_pano), (0, n_max_pano)))
    for key in ('room_types', 'corner_indices', 'room_indices', 'connections'):
        cond[key] = np.pad(cond[key], row_padding)
    cond['src_key_padding_mask'] = np.pad(cond['src_key_padding_mask'], (0, n_max_pano), constant_values=1)
    return arr, cond


def encode_camera_poses(poses):
    """Convert camera positions and headings in degrees to XY, sine and cosine."""
    cameras = np.empty((len(poses), 4))
    for i, pose in enumerate(poses):
        angle = np.radians(pose.rotation)
        cameras[i] = pose.position.x, pose.position.y, np.sin(angle), np.cos(angle)
    return cameras


def set_camera_rows(layout, cameras, camera_start):
    """Write active camera positions and return padded indices and headings."""
    rows = slice(camera_start, camera_start + len(cameras))
    capacity = len(layout) - camera_start
    layout[rows] = cameras[:, :2]
    indices = np.zeros((len(layout), capacity))
    indices[rows] = np.eye(len(cameras), capacity)
    rotations = np.zeros((len(layout), 2))
    rotations[rows] = cameras[:, 2:]
    return {'pano_indices': indices, 'pano_rotations': rotations}


def set_layout_conditions(cond, rooms, vertices, n_max_vertex):
    """Set coordinate constraints and mask unused vertex and camera slots."""
    counts = [len(room['vertices']) for room in rooms]
    panos = cond['pano_indices']
    _, free, shared, vectors = build_vertex_constraints(
        counts, len(panos), angles=cond['wall_params'][:, 0], vertices=vertices
    )
    free[n_max_vertex:] = (panos.sum(axis=0) > 0)[:, None]
    cond['is_new_xy'] = free
    cond['isample_xy'] = shared
    cond['vecs_prev'] = vectors

    n_vertex = sum(counts)
    n_panos = cond['n_panos']
    for key in ['door_mask', 'self_mask', 'gen_mask']:
        cond[key][(n_max_vertex+n_panos):, :] = 1
        cond[key][:, (n_max_vertex + n_panos):] = 1
        cond[key][n_vertex:n_max_vertex, n_max_vertex:] = 1
        cond[key][n_max_vertex:, n_vertex:n_max_vertex] = 1


def group_rows_by_room(sample, cond, n_panos, *, rooms, camera_start):
    """Group vertex and camera rows by room, leaving the first camera's room at -1."""
    camera_positions = sample[camera_start:camera_start + n_panos]

    row_groups = np.full((len(sample), 1), -1, dtype=int)
    room_ids = np.where(cond['room_indices'])[1]
    for room in rooms:
        vertices = room['vertices']
        if len(vertices) < 4:
            continue
        polygon = Polygon(vertices)
        room_rows = np.flatnonzero(room_ids == room['idx'] + 1).tolist()
        contains_origin = False
        for camera_index, pose in enumerate(camera_positions):
            if polygon.contains(Point(pose)):
                if camera_index == 0:
                    contains_origin = True
                room_rows.append(camera_index + camera_start)
        if not contains_origin:
            row_groups[room_rows] = room['idx']
    return row_groups


def pad_list_of_lists(lists, n_cols, n_rows):
    """Pad variable-length wall groups to a fixed tensor using -1 as the sentinel."""
    padded = torch.full((n_rows, n_cols), -1.0)
    for i, group in enumerate(lists):
        padded[i, :len(group)] = torch.as_tensor(group)
    return padded
