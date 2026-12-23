"""Build wall segments, cut openings and convert between endpoints and wall parameters."""

import numpy as np
import torch

from badgr.geometry.primitives import Line2D, Point2D, dist_point_segment, get_nearest_point
from badgr.geometry.transforms import compute_manhattan_angle_tensor, to_range


def _segments(vertices):
    """Return each directed polygon edge with the closing edge last."""
    vertices = np.asarray(vertices, dtype=np.float64)
    return np.concatenate((vertices, np.roll(vertices, -1, axis=0)), axis=1)


def build_walls_from_rooms(rooms):
    """Cut openings into room walls and retain each segment's source room and corner."""
    walls = []
    openings = []
    for index, room in enumerate(rooms):
        kind = room['type_str'].lower()
        if 'door' in kind or 'opening' in kind:
            if 'front' not in kind:
                openings.append((index, _segments(room['vertices'])))
        elif 'window' not in kind:
            walls.extend((line, (index, i)) for i, line in enumerate(_segments(room['vertices'])))

    for index, opening in openings:
        cut_walls = []
        remaining = set(range(len(opening)))
        for line, source in walls:
            if np.linalg.norm(line[2:] - line[:2]) < 1e-4:
                continue
            for edge_index, edge in enumerate(opening):
                segments = cut_line_with_door(line, edge)
                if segments is None:
                    continue
                remaining.discard(edge_index)
                cut_walls.extend((part, source) for part in segments if np.linalg.norm(part[2:] - part[:2]) >= 1e-5)
                break
            else:
                cut_walls.append((line, source))
        # The uncut sides form the door frame.
        cut_walls.extend((opening[i], (index, i)) for i in sorted(remaining))
        walls = cut_walls

    lines = np.asarray([line for line, _ in walls], dtype=np.float64).reshape(-1, 4)
    edges = np.asarray([source for _, source in walls], dtype=np.int64).reshape(-1, 2)
    return lines, edges


def map_wall_edges_to_vertex_indices(ilines_all, model_kwargs, i_batch=None):
    """Look up the layout vertex for each (room index, corner index) pair."""
    if i_batch is None:
        room_indices = model_kwargs['room_indices']
        corner_indices = model_kwargs['corner_indices']
    else:
        room_indices = model_kwargs['room_indices'][i_batch].numpy()
        corner_indices = model_kwargs['corner_indices'][i_batch].numpy()

    n_samples = int(np.sum(room_indices))
    i_room = np.argmax(room_indices, axis=1)[:n_samples] - 1
    i_corner = np.argmax(corner_indices, axis=1)[:n_samples]
    indices = np.concatenate((i_room[:, None], i_corner[:, None]), 1)
    maps = {tuple(index): i for i, index in enumerate(indices)}
    mapped_ilines = [maps[tuple(iline.astype(int))] for iline in ilines_all]
    return mapped_ilines


def cut_line_with_door(line, line_door):
    """Return segments outside a collinear doorway, or None if the wall is unaffected."""
    wall = Line2D.from_list(line)
    door = Line2D.from_list(line_door)
    center = Point2D(*line_door.reshape(2, 2).mean(axis=0))
    if dist_point_segment(wall, center) > 1e-6:
        return None
    direction = line[2:] - line[:2]
    door_direction = line_door[2:] - line_door[:2]
    degrees = np.degrees(np.arctan2(*direction) - np.arctan2(*door_direction))
    if abs(to_range(degrees, [-90, 90])) > 1e-2:
        return None

    # Sort by distance along the wall, but retain the actual door corners so
    # that the returned segments meet the frame exactly.
    length = wall.length()
    if length == 0:
        return None

    def offset(point):
        projected = get_nearest_point(wall, point)
        return np.dot(direction, np.subtract(projected, wall.pt1)) / length

    (start, first), (end, last) = sorted((offset(point), point) for point in door)
    segments = []
    if start > 0:
        segments.append((*wall.pt1, *first))
    if end < length:
        segments.append((*last, *wall.pt2))
    return np.asarray(segments, dtype=np.float64).reshape(-1, 4)


def generate_wall_params_from_xys_connections(xys_global_tensor, indices_walls, wall_degrees=None):
    """Read the start and end of each wall from batched vertex connections."""
    starts = torch.gather(xys_global_tensor, 1, indices_walls[..., :1].expand(-1, -1, 2))
    ends = torch.gather(xys_global_tensor, 1, indices_walls[..., 1:].expand(-1, -1, 2))
    return generate_wall_params_tensor(starts, ends, wall_degrees=wall_degrees)


def generate_wall_params_tensor(lines_from, lines_to, wall_degrees=None):
    """Compute angles and signed offsets, optionally using known angles for unpadded rows."""
    if wall_degrees is None:
        delta = lines_to - lines_from
        angle = to_range(torch.rad2deg(torch.arctan2(delta[..., 0], delta[..., 1])), [0, 360])
        wall_degrees = compute_manhattan_angle_tensor(angle, 3)
    radians = torch.deg2rad(wall_degrees)
    starts = lines_from[:, : radians.shape[1]]
    bias = torch.cos(radians) * starts[..., 0] - torch.sin(radians) * starts[..., 1]
    params = torch.stack((wall_degrees, bias), dim=-1)
    padding = lines_from.shape[1] - params.shape[1]
    return torch.nn.functional.pad(params, (0, 0, 0, padding)) if padding else params


def intersect_walls_batch(wall_params, i_inters, mask_per_wall):
    """Intersect pairs of walls given (angle in degrees, offset) and an active wall mask.

    Return XY coordinates and a validity mask. Padded, inactive and parallel
    pairs have no unique intersection and return zero in both outputs.
    """
    # Some inputs use [-1, -1] for padding, others use [0, 0].
    indices = i_inters.long().clamp_min(0)
    batch = torch.arange(wall_params.shape[0], device=wall_params.device)[:, None, None]
    pairs = wall_params[batch, indices]
    active = mask_per_wall[batch, indices].bool().all(dim=-1) & (i_inters >= 0).all(dim=-1)

    # Each row satisfies cos(angle) * x - sin(angle) * y = offset.
    # Solve the two equations directly, masking the divisor before division
    # so that gradients are finite even for parallel and opposite normals.
    radians = torch.deg2rad(pairs[..., 0])
    a, c = torch.cos(radians).unbind(-1)
    b, d = (-torch.sin(radians)).unbind(-1)
    p, q = pairs[..., 1].unbind(-1)
    det = a * d - b * c
    valid = active & (det.abs() >= 1e-6)
    numerator = torch.stack((d * p - b * q, a * q - c * p), dim=-1)
    xy = numerator / torch.where(valid, det, 1.0).unsqueeze(-1)
    return torch.where(valid.unsqueeze(-1), xy, 0.0), valid.long()


def wall_params_to_xys(wall_params, *, fallback=None):
    """Return the end of each wall in a closed loop, using fallback endpoints for parallel pairs."""
    params = torch.as_tensor(wall_params)
    indices = torch.arange(len(params), device=params.device)
    pairs = torch.stack((indices, indices.roll(-1)), dim=-1)
    active = torch.ones_like(indices, dtype=torch.bool)
    xy, valid = intersect_walls_batch(params[None], pairs[None], active[None])
    result = xy[0].cpu().numpy()
    if fallback is not None:
        result = np.where(valid[0, :, None].cpu().numpy(), result, fallback)
    return result
