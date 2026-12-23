"""Assemble the original ZInD layout and camera initialization from co-visibility data."""
import numpy as np
import torch
from shapely.geometry import Point, Polygon

from badgr.data.layout_encoding import encode_camera_poses, set_camera_rows
from badgr.data.zind.covisibility import (
    initialize_poses_and_walls_from_covisibility,
    move_unupdated_walls,
    sample_largest_room_graph,
)
from badgr.geometry.walls import generate_wall_params_from_xys_connections, wall_params_to_xys


def initialize_zind_layout(
        sample, model_kwargs, *, rooms, scale, n_max_vertex, panos, room_partition, covis_data, graphs, fsid,
        n_sample_proom=1, vps=None, remove_door=False, remove_window=False, remove_unoccupied=False,
        roomids_picked=None):
    """Fill the reference camera rows and estimate a starting layout from ZInD observations."""
    n_wall = int(np.sum(model_kwargs['corner_indices']))
    indices = torch.as_tensor(model_kwargs['connections'], dtype=torch.long)
    wall_params = generate_wall_params_from_xys_connections(torch.as_tensor(sample)[None], indices[None])
    floor_scale = covis_data['scales']['floor_scales'].get(fsid, 1.0)
    pano_groups = group_cameras_by_room(rooms, panos, room_partition)
    # Preserve the camera order override used by the original ZInD initializer.
    orders, panoids, poses, heights = sample_largest_room_graph(
        panos, covis_data['floor_covis'], scale, floor_scale, pano_groups, n_sample_proom,
        roomids_picked=roomids_picked, orders_picked_input=[2, 4, 61, 48, 49, 50, 31, 29, 24, 18, 43, 60, 63, 66],
    )
    if not orders:
        return None, None, None, None
    for i, panoid in enumerate(panoids):
        heights[i] *= covis_data['scales']['pano_to_room_scale'][panoid]

    poses_new, is_pano_gt, wall_params_new, wall_updated = initialize_poses_and_walls_from_covisibility(
        panoids, orders, poses, covis_data, scale, floor_scale, wall_params, n_wall, vps=vps
    )
    wall_params_new, is_wall_gt, id_rooms_unused, id_windows, id_door_objs = move_unupdated_walls(
        wall_updated, wall_params_new, model_kwargs, wall_params, n_wall, scale, rooms,
        graphs=graphs, remove_unoccupied=remove_unoccupied, poses_old=poses
    )
    if remove_window:
        id_rooms_unused += id_windows
    if remove_door:
        id_rooms_unused += id_door_objs

    sample_new = sample.copy()
    room_ids = np.where(model_kwargs['room_indices'][:n_wall])[1]
    for room_id in np.unique(room_ids):
        rows = np.flatnonzero(room_ids == room_id)
        end_rows = np.roll(rows, -1)
        sample_new[end_rows] = wall_params_to_xys(wall_params_new[0, rows], fallback=sample[end_rows])

    n_panos = min(len(poses), len(sample) - n_max_vertex)
    camera_rows = slice(n_max_vertex, n_max_vertex + n_panos)
    cameras = encode_camera_poses(poses[:n_panos])
    predicted = encode_camera_poses(poses_new[:n_panos])
    new_fields = set_camera_rows(sample, cameras, n_max_vertex)
    sample_new[camera_rows] = predicted[:, :2]
    is_row_gt = np.zeros(len(sample))
    n_walls = min(len(is_wall_gt), n_max_vertex)
    is_row_gt[:n_walls] = is_wall_gt[:n_walls]
    is_row_gt[camera_rows] = is_pano_gt[:n_panos]
    raw = {
        'poses_tensor': torch.from_numpy(cameras[None]),
        'poses_tensor_noised': torch.from_numpy(predicted[None]),
        'wall_params': wall_params,
        'wall_params_noised': wall_params_new,
        'is_row_gt': is_row_gt,
        'z_cam': torch.tensor(heights[:n_panos])[None, :, None],
        'panoids_picked': panoids[:n_panos],
        'orders_picked': orders[:n_panos],
    }
    return sample_new, raw, new_fields, id_rooms_unused


def group_cameras_by_room(rooms, panos, room_partition):
    """Map camera order numbers to the containing room and optional room partition."""
    pano_groups = {}
    for i, room in enumerate(rooms):
        kind = room['type_str'].lower()
        if 'window' in kind or 'front' in kind:
            continue
        parts = room_partition[i]
        regions = enumerate(part.T for part in parts) if parts else [(None, room['vertices'])]
        for part_index, vertices in regions:
            polygon = Polygon(vertices)
            for _, pose, (order, _) in panos[i]:
                if polygon.contains(Point(pose[0], pose[1])):
                    pano_groups[order] = (i, part_index)
    return pano_groups


def remove_rooms_by_id(arr, arr_new, cond, id_rooms_unused, rooms):
    """Remove selected rooms from both layouts and remap observations and constraints in place."""
    capacity = len(cond['i_intersections'])
    room_ids = np.where(cond['room_indices'][:capacity])[1]
    removed = np.zeros(capacity, dtype=bool)
    removed[:len(room_ids)] = np.isin(room_ids, id_rooms_unused)
    retained = np.flatnonzero(~removed)
    remap = np.arange(capacity) - removed.cumsum()

    # Observation labels carry the room, corner and absolute vertex index.
    labels = {}
    row = 0
    for room_id, room in enumerate(rooms):
        for corner in range(len(room['vertices'])):
            if not removed[row]:
                labels[room_id, corner, row] = (room_id, corner, remap[row])
            row += 1
    for pano in cond['label']:
        for label in pano:
            key = tuple(int(value) for value in label)
            label[:] = label.new_tensor(labels.get(key, (-1, -1, -1)))

    def compact(values, fill=0):
        # These NumPy views also update the loader's CPU tensors in place.
        rows = np.asarray(values)[:capacity]
        rows[:len(retained)] = rows[retained]
        rows[len(retained):] = fill

    compact(arr)
    compact(arr_new)
    for field in ('room_types', 'corner_indices', 'room_indices', 'edge_invalid_all', 'is_new_xy'):
        compact(cond[field])
    compact(cond['src_key_padding_mask'], 1)
    compact(cond['row_groups'], -1)
    compact(cond['is_row_gt'][0])
    for field in ('wall_params', 'wall_params_pred'):
        compact(cond[field], np.asarray(cond[field])[-1].copy())
    for field in ('connections', 'i_intersections'):
        compact(cond[field])
        rows = np.asarray(cond[field])[:capacity]
        rows[:] = remap[rows.astype(int)].clip(min=0)

    # Shared coordinates and oblique runs store indices in different columns.
    for field, columns in (('isample_xy', [0, 1]), ('vecs_prev', [2, 4, 5])):
        compact(cond[field], np.nan)
        rows = cond[field][:capacity]
        indices = rows[:, columns]
        valid = np.isfinite(indices)
        indices[valid] = remap[indices[valid].astype(int)]
        rows[:, columns] = indices

    # Compact both mask axes without shifting the camera block.
    cameras = np.arange(capacity, len(arr))
    source = np.r_[retained, cameras]
    target = np.r_[np.arange(len(retained)), cameras]
    for field in ('door_mask', 'self_mask', 'gen_mask'):
        mask = np.ones_like(cond[field])
        mask[np.ix_(target, target)] = cond[field][np.ix_(source, source)]
        cond[field] = mask

    for field in ('n_vertex', 'n_non_window'):
        cond[field] -= int(removed.sum())
    return arr, arr_new
