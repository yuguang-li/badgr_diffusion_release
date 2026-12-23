"""Attach door polygons to room edges and resolve overlapping doors."""

from itertools import combinations
from typing import NamedTuple

import networkx as nx
import numpy as np
import torch
from shapely.geometry import Polygon

from badgr.geometry.primitives import Line2D, Point2D, dist_point_segment, get_nearest_point
from badgr.geometry.rooms import extract_room_polygons, orient_polygon_clockwise
from badgr.geometry.transforms import to_range


def _longest_edges(xys):
    lengths = np.linalg.norm(np.roll(xys, -1, axis=0) - xys, axis=1)
    return np.argsort(-lengths, kind='stable')[:2].tolist()


def attach_doors_to_rooms(rooms):
    """Snap doors to room walls in place and return indices of doors that failed to attach."""
    doors = []
    walls = {}
    for index, room in enumerate(rooms):
        if 'door' in room['type_str'].lower():
            doors.append(index)
        else:
            walls[index] = room['vertices'].numpy()

    failed = []
    for index in doors:
        door = rooms[index]
        xys = door['vertices'].numpy()
        if len(xys) != 4:
            failed.append(index)
            continue
        first, second = _longest_edges(xys)
        if abs(first - second) == 2:
            vertices, attached = _fit_door(walls, door, (first, second))
        else:
            # For skewed doors try both pairs of opposite sides.
            attached = False
            best_distance = np.inf
            for start in (0, 1):
                candidate, success = _fit_door(walls, door, (start, start + 2))
                if not success:
                    continue
                distance = door_to_wall_distance(
                    *np.roll(xys, -start, axis=0), candidate[start].numpy(), candidate[start + 2].numpy()
                )
                if distance <= best_distance:
                    vertices, attached = candidate, True
                    best_distance = distance
        if attached:
            door['vertices'] = orient_polygon_clockwise(vertices)
        else:
            failed.append(index)
    return failed


def remove_overlapping_doors(rooms):
    """Keep the smallest door in each overlapping group and return the removed room indices."""
    polygons = {
        i: Polygon(room['vertices'])
        for i, room in enumerate(rooms)
        if 'door' in room['type_str'].lower() and 'front' not in room['type_str'].lower()
    }
    graph = nx.Graph()
    graph.add_nodes_from(polygons)
    for i, j in combinations(polygons, 2):
        if polygons[i].intersection(polygons[j]).area > 0:
            graph.add_edge(i, j)

    removed = []
    for group in nx.connected_components(graph):
        ordered = sorted(group, key=lambda i: (polygons[i].area, i))
        removed.extend(ordered[1:])
    return [room for i, room in enumerate(rooms) if i not in removed], removed


def _project_side(side, wall):
    """Clamp a side to its updated wall while avoiding collapse at a wall endpoint."""
    points = [Point2D(*xy) for xy in side]
    projected = [get_nearest_point(wall, point) for point in points]
    if projected[0] == projected[1]:
        extended = [get_nearest_point(wall, point, clamp=False) for point in points]
        # Keep the more distant endpoint clamped and translate the other by
        # the same perpendicular displacement.
        far = int(projected[0].dist_to(extended[0]) < projected[1].dist_to(extended[1]))
        delta = np.asarray(extended[far]) - side[far]
        projected[1 - far] = Point2D(*(side[1 - far] + delta))
    return np.asarray(projected)


def _reattach_side(original, proposed, walls):
    midpoint = Point2D(*original.mean(axis=0))
    for old_wall, new_wall in walls:
        if dist_point_segment(old_wall, midpoint) < 1e-3:
            return _project_side(proposed, new_wall)
    return None


def reattach_doors(arr, arr_new, cond):
    """Update openings in one layout in place, keeping unmatched proposals unchanged."""
    rooms = extract_room_polygons(arr, cond, '', n_max_vertex=len(arr))
    rows = np.flatnonzero(np.asarray(cond['src_key_padding_mask']) == 0)
    proposed = arr_new.detach().cpu().numpy() if torch.is_tensor(arr_new) else arr_new
    walls = []
    openings = []
    start = 0
    for room in rooms:
        vertices = room['vertices'].numpy()
        indices = rows[start : start + len(vertices)]
        start += len(vertices)
        if room['type_str'] in {'Front Door', 'Interior Door', 'Window', 'Opening'}:
            if len(vertices) == 4:
                openings.append((vertices, indices))
            continue
        updated = proposed[indices]
        for i in range(len(vertices)):
            walls.append(
                (
                    Line2D.from_list(vertices[[i, (i + 1) % len(vertices)]]),
                    Line2D.from_list(updated[[i, (i + 1) % len(vertices)]]),
                )
            )

    for vertices, indices in openings:
        # Start with the longest side, then visit its opposite in polygon order.
        first, _ = _longest_edges(vertices)
        order = np.roll(np.arange(4), -first)
        door_rows = indices[order]
        original = vertices[order]
        side_a, side_b = proposed[door_rows].reshape(2, 2, 2)
        new_a = _reattach_side(original[:2], side_a, walls)
        new_b = _reattach_side(original[2:], side_b, walls)
        if new_a is None and new_b is None:
            continue
        # Opposite sides traverse the opening in reverse directions.
        if new_a is None:
            new_a = side_a + (new_b - side_b)[::-1]
        elif new_b is None:
            new_b = side_b + (new_a - side_a)[::-1]

        adjusted = _align_sides(np.concatenate((new_a, new_b)))
        if torch.is_tensor(arr_new):
            arr_new[door_rows] = adjusted.to(arr_new)
        else:
            arr_new[door_rows] = adjusted.numpy()
    return arr_new


class _WallMatch(NamedTuple):
    distance: float
    room: int
    edge: int
    projection: Line2D
    angle: float


def _wall_matches(walls, side):
    """Find opposing walls that contain the projection of a door midpoint."""
    midpoint = Point2D(*side.mean(axis=0))
    angle = np.degrees(np.arctan2(*(side[1] - side[0])))
    matches = []
    for room, vertices in walls.items():
        for index, (start, end) in enumerate(zip(vertices, np.roll(vertices, -1, axis=0))):
            wall_angle = np.degrees(np.arctan2(*(end - start)))
            if abs(to_range(wall_angle - angle, [0, 360]) - 180) > 5:
                continue
            wall = Line2D(Point2D(*start), Point2D(*end))
            nearest = get_nearest_point(wall, midpoint)
            if nearest.dist_to(get_nearest_point(wall, midpoint, clamp=False)) > 1e-6:
                continue
            projection = Line2D(*(get_nearest_point(wall, Point2D(*pt)) for pt in side))
            matches.append(_WallMatch(midpoint.dist_to(nearest), room, index, projection, wall_angle))
    return sorted(matches)


def _fit_door(walls, door, edges):
    """Fit the nearer side first, then place the other side across the wall."""
    vertices = door['vertices']
    xys = vertices.numpy()
    matches = [_wall_matches(walls, xys[[i, (i + 1) % 4]]) for i in edges]
    front = 'front' in door['type_str'].lower()
    if not any(matches) or (not front and not all(matches)):
        return vertices, False
    if not matches[0] or (matches[1] and matches[1][0] < matches[0][0]):
        matches.reverse()

    nearest = matches[0][0]
    first = vertices.new_tensor(nearest.projection)
    if front:
        # A front door has only one adjacent room. Place its other edge outside.
        room = Polygon(walls[nearest.room])
        for angle in (nearest.angle - 90, nearest.angle + 90):
            rad = np.radians(angle)
            normal = vertices.new_tensor([np.sin(rad), np.cos(rad)])
            second = first.flip(0) + 0.01 * normal
            if room.intersection(Polygon(torch.cat((first, second)))).area <= 1e-6:
                break
    else:
        opposite = min(
            matches[1],
            key=lambda match: dist_point_segment(match.projection, nearest.projection.pt1, clamp=False),
        )
        second = vertices.new_tensor(opposite.projection)
        if torch.norm(second.mean(dim=0) - first.mean(dim=0)) >= 0.016:
            return vertices, False

    return _align_sides(torch.cat((first, second))), True


def _align_sides(vertices):
    """Trim the longer of two opposite door edges to align their endpoints."""
    a, b, c, d = (Point2D(*xy) for xy in vertices)
    return torch.tensor(
        [
            _trim_overhang(a, b, c, d),
            _trim_overhang(b, a, d, c),
            _trim_overhang(c, d, a, b),
            _trim_overhang(d, c, b, a),
        ]
    )


def _trim_overhang(pt1, pt2, pt3, pt4):
    """Project an overhanging endpoint back to the extent of the opposite side."""
    edge34 = Line2D(pt3, pt4)
    edge12 = Line2D(pt1, pt2)
    pt_non_clamp = get_nearest_point(edge34, pt1, clamp=False)
    pt_clamp = get_nearest_point(edge34, pt1, clamp=True)
    needs_update = pt_clamp.dist_to(pt_non_clamp) > 1e-4
    if not needs_update:
        return pt1
    return get_nearest_point(edge12, pt4, clamp=False)


def door_to_wall_distance(v1, v2, v3, v4, v1_new, v3_new):
    """Measure how far the adjusted door corners extend beyond the original door width."""
    width1 = np.linalg.norm(v1 - v4, 2, 0)
    delta_vec = np.concatenate((v1[None, :], v3[None, :]), 0) - np.concatenate((v1_new[None, :], v3_new[None, :]), 0)
    delta_d = v2 - v1
    degree_d = np.degrees(np.arctan2(delta_d[0], delta_d[1]))
    vec_d_out = np.array([np.sin(np.radians(degree_d - 90)), np.cos(np.radians(degree_d - 90))])
    vec_d_out = np.concatenate((vec_d_out[None, :], -vec_d_out[None, :]), 0)
    distances1 = np.array([np.dot(delta_vec[i_row], vec_d_out[i_row]) for i_row in range(delta_vec.shape[0])])
    distances1 = np.where(distances1 > 0, np.maximum(distances1 - width1, 0), -distances1)
    distance1 = np.sum(distances1)
    return distance1
