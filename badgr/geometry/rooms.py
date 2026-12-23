"""Convert between padded layout vertices and clockwise room polygons."""
import torch
from shapely.geometry import Polygon

from badgr.data.constants import ROOM_CLASS

ROOM_CLASS_REVERSE = {val: key for key, val in ROOM_CLASS.items()}


def extract_room_polygons(sample_in, model_kwargs_in, prefix, i_batch=0, n_max_vertex=100):
    """Group consecutive unpadded vertices into rooms, excluding camera slots."""
    batched = sample_in.ndim == 3
    sample = sample_in[i_batch] if batched else sample_in

    def field(name):
        values = model_kwargs_in[prefix + name]
        return values[i_batch] if batched else values

    padding = field('src_key_padding_mask')
    indices = field('room_indices')
    room_types = field('room_types')
    rooms = []
    poly = []
    for i_pt, point in enumerate(sample[:n_max_vertex]):
        if padding[i_pt] == 1:
            continue
        if not poly or (indices[i_pt] != indices[i_pt - 1]).any():
            poly = []
            rooms.append({'idx': len(rooms), 'vertices': poly, 'edges': []})
        poly.append((point[0], point[1]))
        rooms[-1]['type'] = room_types[i_pt].argmax()

    for room in rooms:
        room['vertices'] = torch.tensor(room['vertices'])
        room['type_str'] = ROOM_CLASS_REVERSE[int(room['type'])]
    return rooms


def orient_polygon_clockwise(contours):
    """Keep the first corner fixed for XY vertices or OpenCV (N, 1, 2) contours."""
    vertices = contours.reshape(-1, 2)
    if torch.is_tensor(vertices):
        vertices = vertices.detach().cpu().numpy()
    if not Polygon(vertices).exterior.is_ccw:
        return contours
    return contours[[0, *range(len(contours) - 1, 0, -1)]]
