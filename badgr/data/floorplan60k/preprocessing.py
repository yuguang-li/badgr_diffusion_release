"""Select connected FloorPlan60K layouts and prepare rooms, openings and camera counts."""

import numpy as np
from networkx import Graph, connected_components
from shapely.geometry import Point, Polygon

from badgr.data.room_preprocessing import build_room_graph as build_layout_graph
from badgr.data.room_preprocessing import define_room_name, scale_floor


def prepare_floor(floor, *, scale_buffer, max_corners, max_rooms):
    """Return normalized rooms, the original scale and graph edges, or None for skipped floors."""
    if floor['curve'] or floor['island']:
        return None

    room_objs = floor['rs'] + floor['ds'] + floor['ws'] + floor['os']
    contains_isolated_ccs = find_isolated_ccs(room_objs)
    if contains_isolated_ccs:
        return None
    edges_graph, door_ids = build_room_graph(floor)
    room_names = define_room_name(floor)
    new_floor, scale_up = scale_floor(floor, buffer=scale_buffer)
    pano_xys = [pano['pose'][:2] for pano in new_floor['ps']]

    rooms = []
    for i_room, room in enumerate(new_floor['rs']):
        vertices = room['vertices'].numpy()
        room_type = room_names[i_room]
        n_panos = compute_number_panos(vertices, pano_xys)
        rooms.append([vertices, room_type, n_panos, room['prts']])
    n_max_room_corners = np.max([len(room[0]) for room in rooms])

    wf_types = [('ds', 12), ('ws', 13), ('os', 14)]
    for [wf_type, type_code] in wf_types:
        for iwf, wf in enumerate(new_floor[wf_type]):
            vertices = wf['vertices'].numpy()
            room_type = type_code
            n_panos = compute_number_panos(vertices, pano_xys)
            polygon_id = f'{wf_type[:1]}-{iwf}'
            if polygon_id in door_ids and polygon_id.startswith('d'):
                room_type = 11
            rooms.append([vertices, room_type, n_panos, []])

    if n_max_room_corners > max_corners - 1 or len(rooms) > max_rooms - 2 or len(rooms) == 0:
        return None

    return rooms, scale_up, edges_graph


def build_room_graph(floor):
    """Return layout edges and single-room fixtures without filtering isolated polygons."""
    edges, single_room_ids, _ = build_layout_graph(floor)
    return edges, single_room_ids


def find_isolated_ccs(shapes, threshold=0.15):
    """Check whether the floor splits into disconnected groups of polygons."""
    polys = [Polygon(shape['vertices']) for shape in shapes]

    g_room = Graph()
    for i in range(len(polys)):
        g_room.add_node(i)

    for i in range(len(polys)):
        for j in range(i, len(polys)):
            if polys[i].distance(polys[j]) < threshold:
                g_room.add_edge(i, j)

    return len([*connected_components(g_room)]) > 1


def compute_number_panos(vertices, pano_xys):
    """Count camera positions strictly inside the polygon."""
    poly = Polygon(vertices)
    points = [Point(xy[0], xy[1]) for xy in pano_xys]
    n_panos = np.sum([poly.contains(pt) for pt in points])
    return n_panos
