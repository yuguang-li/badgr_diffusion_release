"""Prepare a single training floor for bundle adjustment and batched panorama rendering."""

import numpy as np
import torch
from shapely.geometry import Polygon

from badgr.data.constants import ROOM_CLASS
from badgr.data.layout_encoding import encode_camera_poses, pad_list_of_lists, set_camera_rows, set_layout_conditions
from badgr.geometry.wall_topology import wall_pairs_by_vertex
from badgr.geometry.walls import (
    build_walls_from_rooms,
    generate_wall_params_from_xys_connections,
    map_wall_edges_to_vertex_indices,
)
from badgr.planar_ba.inputs import generate_raw_sample_batch_noised
from badgr.simulation.pose_sampling import sample_camera_poses


def build_synthetic_training_scene(
    layout, cond, rooms, *, idx, n_max_vertex, n_max_wall_group, panos_per_room, gen_door,
    scale, min_dist_door, min_dist_room, z_range=None, room_partition=None, pose_cache=None, rotation=0,
):
    """Fill the padded layout and its conditioning fields in place, before collation."""
    candidates = None
    if pose_cache:
        candidates = {key: pose_cache[key][idx] for key in ('n_panos', 'n_poses_all', 'poses_all')}

    # A large room without a recorded camera still gets a training view.
    counts = [
        1 if count == 0 and Polygon(room['vertices']).area * scale * scale > 4 else count
        for room, count in zip(rooms, panos_per_room)
    ]
    poses = sample_camera_poses(
        rooms, gen_door=gen_door, n_panos=counts, room_partition=room_partition,
        threshold_setup=dict(scale=scale, min_dist_door=min_dist_door, min_dist_room=min_dist_room),
        pano_samples=candidates, rotation=rotation,
    )
    n_max_pano = len(layout) - n_max_vertex
    poses = poses[:n_max_pano]
    cond['idx'] = torch.tensor(idx)
    cond['scale'] = scale
    cond['n_panos'] = torch.tensor(len(poses))
    _set_camera_conditions(layout, cond, poses, n_max_vertex, n_max_pano, z_range)
    _set_renderer_inputs(cond, rooms, n_max_vertex, n_max_pano, n_max_wall_group)
    set_layout_conditions(cond, rooms, layout, n_max_vertex)


def _set_camera_conditions(layout, cond, poses, n_max_vertex, n_max_pano, z_range):
    """Encode camera rows and prepare padded pose, height and wall parameters."""
    n_panos = len(poses)
    cameras = encode_camera_poses(poses)
    cond.update(set_camera_rows(layout, cameras, n_max_vertex))
    # The first camera stays fixed during optimization.
    cond['src_key_padding_mask'][n_max_vertex + 1:n_max_vertex + n_panos] = 0

    scale = cond['scale']
    low, high = z_range or (0.2 * scale, 0.2 * scale)
    heights = torch.rand(n_panos) * (high - low) + low
    connections = torch.as_tensor(cond['connections'][:n_max_vertex], dtype=torch.long)
    sample = {
        'poses_tensor_noised': torch.from_numpy(cameras)[None],
        'wall_params_noised': generate_wall_params_from_xys_connections(
            torch.as_tensor(layout)[None], connections[None]
        ),
        'z_cam': heights[None, :, None],
    }
    poses_global, walls, z_cam, _ = generate_raw_sample_batch_noised([sample], n_max_pano, n_max_vertex)
    cond['poses_global'] = poses_global[0]
    cond['wall_params'] = walls[0]
    cond['z_cam'] = z_cam[0] / scale
    cond['i_intersections'] = wall_pairs_by_vertex(connections)


def _set_renderer_inputs(cond, rooms, n_max_vertex, n_max_pano, n_max_wall_group):
    """Broadcast merged segments to active cameras and retain their original wall IDs."""
    lines = torch.as_tensor(cond['lines'])
    wall_ids = torch.as_tensor(cond['ilines'])
    n_lines = len(lines)
    n_panos = int(cond['n_panos'])
    # Training expects the segment count as both a one-element vector and a scalar.
    cond['n_vertex'] = torch.tensor([n_lines])
    cond['n_lines'] = torch.tensor(n_lines)
    cond['lines'] = lines.new_zeros((n_max_pano, n_max_vertex, 4))
    cond['ilines'] = wall_ids.new_full((n_max_pano, n_max_vertex), -1)
    cond['lines'][:n_panos, :n_lines] = lines
    cond['ilines'][:n_panos, :n_lines] = wall_ids

    # Validity is indexed by the original vertices, even when segments were merged.
    _, edges = build_walls_from_rooms(rooms)
    vertices = map_wall_edges_to_vertex_indices(edges, cond)
    door_vertices = [v for v, (room, _) in zip(vertices, edges) if 'door' in rooms[room]['type_str'].lower()]
    n_walls = int(cond['corner_indices'].sum())
    valid = torch.full((n_max_vertex,), -1.0, dtype=torch.float64)
    valid[:n_walls] = 1
    valid[door_vertices] = 0
    cond['nlines_orig'] = torch.tensor(n_walls)
    cond['is_line_invalid_map'] = valid.repeat(n_max_pano, 1)
    classes = np.nonzero(cond['room_types'][:n_max_vertex])[1]
    cond['n_non_window'] = torch.tensor(np.flatnonzero(classes != ROOM_CLASS['Window'])[-1] + 1)

    cond['wall_groups'] = pad_list_of_lists(cond['wall_groups'], n_max_wall_group, n_max_wall_group)
    junctions = torch.as_tensor(cond['line_junctions'])
    padding = torch.full((n_max_vertex - len(junctions), 2, 2), -1.0)
    cond['line_junctions'] = torch.cat((junctions, padding))
