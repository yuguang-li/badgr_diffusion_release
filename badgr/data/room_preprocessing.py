"""Normalize annotated floors, label rooms and build connectivity for FloorPlan60K and ZInD."""

import copy

import torch
from networkx import Graph
from shapely.geometry import Point, Polygon

from badgr.data.constants import ROOM_CLASS, ROOM_KEYS, ROOM_KEYS_ORDER


def scale_floor(floor, buffer=0.2):
    """Center and scale a copy of the floor and return its original units per layout unit."""
    new_floor = copy.deepcopy(floor)

    rooms = [room['vertices'] for room in floor['rs']]
    rooms = torch.cat(rooms, 0) if rooms else torch.zeros((0, 2))
    doors = [room['vertices'] for room in floor['ds']]
    doors = torch.cat(doors, 0) if doors else torch.zeros((0, 2))
    windows = [room['vertices'] for room in floor['ws']]
    windows = torch.cat(windows, 0) if windows else torch.zeros((0, 2))
    openings = [room['vertices'] for room in floor['os']]
    openings = torch.cat(openings, 0) if openings else torch.zeros((0, 2))

    xys = torch.cat((rooms, doors, windows, openings), 0)
    minx, maxx = xys[:, 0].min(), xys[:, 0].max()
    miny, maxy = xys[:, 1].min(), xys[:, 1].max()

    centers = torch.tensor([(minx + maxx) / 2, (miny + maxy) / 2])
    long_axis_len = max(maxx - minx, maxy - miny)
    scale_down = 2.0 * (1 - buffer) / long_axis_len
    scale_up = 1 / scale_down

    for room in new_floor['rs']:
        room['vertices'] = (room['vertices'] - centers) * scale_down
        room['prts'] = [
            [rsid, (torch.tensor(poly.boundary.xy) - centers[:, None].repeat(1, len(poly.boundary.xy[0]))) * scale_down]
            for rsid, poly in room['prts']
        ]
    for door in new_floor['ds']:
        door['vertices'] = (door['vertices'] - centers) * scale_down
    for window in new_floor['ws']:
        window['vertices'] = (window['vertices'] - centers) * scale_down
    for opening in new_floor['os']:
        opening['vertices'] = (opening['vertices'] - centers) * scale_down
    for pano in new_floor['ps']:
        pano['pose'][0] = (pano['pose'][0] - centers[0]) * scale_down
        pano['pose'][1] = (pano['pose'][1] - centers[1]) * scale_down
    for pin in new_floor['tx'].values():
        pin['xy'][0] = (pin['xy'][0] - centers[0]) * scale_down
        pin['xy'][1] = (pin['xy'][1] - centers[1]) * scale_down

    return new_floor, scale_up


def define_room_name(floor):
    """Assign each room the highest-priority label among the pins inside it."""
    labels = {key: room for room, keys in ROOM_KEYS.items() for key in keys}
    pins = []
    for pin in floor['tx'].values():
        text = pin['str'].lower()
        label = next((room for key, room in labels.items() if key in text), 'Unknown')
        pins.append((Point(pin['xy']), label))

    room_types = []
    for room in floor['rs']:
        polygon = Polygon(room['vertices'])
        matches = (label for point, label in pins if polygon.contains(point))
        label = min(matches, key=lambda name: ROOM_KEYS_ORDER.get(name, 999), default='Unknown')
        room_types.append(ROOM_CLASS[label])
    return room_types


def build_room_graph(floor):
    """Return layout edges, single-room fixture IDs and isolated polygon IDs.

    Node indices follow the order of rooms, doors, windows and openings in the
    packed layout. A fixture touching two rooms also connects the rooms directly.
    """
    rooms = {f'r-{index}': Polygon(room['vertices']) for index, room in enumerate(floor['rs'])}
    fixtures = Graph()
    fixtures.add_nodes_from(rooms)
    neighbors = Graph()
    neighbors.add_nodes_from(rooms)
    single_room_ids = []
    for field in ('ds', 'ws', 'os'):
        for index, item in enumerate(floor[field]):
            fixture_id = f'{field[0]}-{index}'
            polygon = Polygon(item['vertices'])
            fixtures.add_node(fixture_id)
            for room_id, room in rooms.items():
                if polygon.distance(room) < 0.03:
                    fixtures.add_edge(fixture_id, room_id)
            touching = list(fixtures.neighbors(fixture_id))
            if len(touching) == 2:
                neighbors.add_edge(*touching)
            elif len(touching) > 2:
                print('Door vertex connected to more than 2 corners. Discarding this door...')
            elif len(touching) == 1:
                single_room_ids.append(fixture_id)

    indices = {node: index for index, node in enumerate(fixtures)}
    edges = [(indices[first], indices[second]) for graph in (fixtures, neighbors) for first, second in graph.edges()]
    isolated = [node for node in fixtures if fixtures.degree(node) == 0]
    return edges, single_room_ids, isolated
