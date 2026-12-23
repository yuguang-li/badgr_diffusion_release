"""ZInD tour 0629 and a synthetic eight-room apartment for RPLAN."""
from pathlib import Path

import numpy as np
import torch

from badgr.data.constants import ROOM_CLASS
from badgr.data.floorplan_io import CAPACITY, FIELDS
from badgr.geometry.walls import build_walls_from_rooms
from badgr.simulation.projection import render_panorama_boundaries


# Coordinates in decimetres. One normalized unit spans 8 m, with cameras 1.6 m high.
DM_PER_UNIT = 80
CENTER = np.array([64, 53])


def _rectangle(left, bottom, right, top):
    return [(left, bottom), (left, top), (right, top), (right, bottom)]


# Clockwise room outlines and (x, y, heading in degrees) for each panorama.
ROOMS = [
    ("Living Room", [(0, 19), (0, 64), (39, 64), (39, 76), (62, 76), (62, 64),
                     (94, 64), (94, 57), (128, 57), (128, 44), (87, 44), (87, 36),
                     (61, 36), (61, 0), (40, 0), (40, 19)], [(26, 44, 17), (81, 51, 103)]),
    ("Bedroom", [(0, 65), (0, 96), (9, 96), (9, 104), (38, 104), (38, 65)],
     [(12, 81, 63), (28, 90, 142)]),
    ("Bathroom", _rectangle(39, 77, 63, 104), [(46, 86, -34), (55, 97, 171)]),
    ("Bedroom", _rectangle(64, 65, 94, 108), [(74, 76, -68), (84, 94, 28)]),
    ("Kitchen", _rectangle(95, 58, 128, 92), [(104, 69, 39), (117, 80, 91)]),
    ("Bedroom", [(87, 0), (87, 43), (128, 43), (128, 9), (119, 9), (119, 0)],
     [(98, 28, -22), (113, 15, -123)]),
    ("Bathroom", _rectangle(62, 6, 86, 35), [(70, 25, 113), (78, 14, 14)]),
    ("Balcony", _rectangle(5, 0, 39, 18), [(20, 9, -78)]),
]

# Door jambs span the gap between the two adjoining rooms. The front door stays closed.
DOORS = [
    ((0, 1), (18, 64, 29, 65)),
    ((1, 2), (38, 81, 39, 91)),
    ((0, 3), (68, 64, 79, 65)),
    ((0, 4), (102, 57, 118, 58)),
    ((0, 5), (91, 43, 102, 44)),
    ((0, 6), (61, 21, 62, 31)),
    ((0, 7), (12, 18, 30, 19)),
    ((0,), (43, -1, 54, 0)),
]


def _layout():
    """Connect each pair of neighbours to one another and to their door."""
    polygons = [(kind, corners) for kind, corners, _ in ROOMS]
    adjacent = np.zeros((len(ROOMS) + len(DOORS),) * 2, dtype=bool)
    for neighbours, bounds in DOORS:
        door = len(polygons)
        frame = _rectangle(*bounds)
        # The checkpoints expect door polygons to start on a long edge.
        if bounds[2] - bounds[0] > bounds[3] - bounds[1]:
            frame = frame[1:] + frame[:1]
        polygons.append(("Interior Door" if len(neighbours) == 2 else "Front Door", frame))
        for i in neighbours:
            adjacent[i, door] = adjacent[door, i] = True
        if len(neighbours) == 2:
            i, j = neighbours
            adjacent[i, j] = adjacent[j, i] = True

    rooms = [dict(type_str=kind, vertices=(np.asarray(corners) - CENTER) / DM_PER_UNIT)
             for kind, corners in polygons]
    return rooms, adjacent


def _observations(rooms, counts, cameras, rotations, heights):
    """Cut doorways and render the same 512-column panoramas as in training."""
    lines, edges = build_walls_from_rooms(rooms)
    rows, segments = render_panorama_boundaries(
        torch.from_numpy(lines)[None, None],
        torch.from_numpy(np.column_stack((cameras, rotations)))[None],
        torch.from_numpy(heights)[None, :, None],
        rotate_180=True, n_line_sample=1500,
    )
    # Each cut segment still belongs to an original polygon edge.
    starts = counts.cumsum() - counts
    wall_ids = starts[edges[:, 0]] + edges[:, 1]
    seen = segments[0].numpy()
    # Door jambs can occlude a ray but are excluded from bundle adjustment.
    return rows[0].numpy(), wall_ids[seen], edges[seen, 0] < len(ROOMS)


def apartment():
    """Return model inputs and a separate clean layout for the demo comparison."""
    rooms, adjacent = _layout()
    rings = [room["vertices"] for room in rooms]
    counts = np.array([len(ring) for ring in rings])
    classes = np.array([ROOM_CLASS[room["type_str"]] for room in rooms])
    vertices = np.concatenate(rings)
    poses = np.array([pose for _, _, views in ROOMS for pose in views])
    cameras = (poses[:, :2] - CENTER) / DM_PER_UNIT
    yaw = np.deg2rad(poses[:, 2])
    rotations = np.column_stack((np.sin(yaw), np.cos(yaw)))
    heights = np.full(len(cameras), 16 / DM_PER_UNIT)

    rows, wall_ids, valid = _observations(rooms, counts, cameras, rotations, heights)

    # This draw keeps every camera in its room and preserves all directed edges.
    rng = np.random.default_rng(5575)
    wall_sigma = 5.0 / DM_PER_UNIT
    door_sigma = 2.5 / DM_PER_UNIT
    camera_sigma = 6.5 / DM_PER_UNIT
    noisy, angles = [], []
    for i, ring in enumerate(rings):
        delta = np.roll(ring, -1, axis=0) - ring
        angles.append(np.rad2deg(np.arctan2(delta[:, 0], delta[:, 1])) % 360)
        if i < len(ROOMS):
            offsets = rng.normal(0, wall_sigma, (len(ring), 1))
            noisy.append(ring + np.where(delta == 0, offsets, np.roll(offsets, 1, axis=0)))
        else:
            noisy.append(ring + rng.normal(0, door_sigma, 2))
    initial = cameras.copy()
    initial[1:] += rng.normal(0, camera_sigma, initial[1:].shape)
    floor = dict(
        vertices_init=np.concatenate(noisy),
        camera_translations_init=initial,
        camera_rotations=rotations,
        camera_heights=heights,
        wall_angles_deg=np.concatenate(angles),
        polygon_vertex_counts=counts,
        polygon_classes=classes,
        polygon_adjacency=adjacent,
        floor_boundary_rows=rows,
        column_to_wall=wall_ids,
        valid_mask=valid,
    )
    return floor, (vertices, cameras)


def load_demo(dataset):
    """Keep the display and scoring data separate from the model input."""
    if dataset == "rplan":
        floor, (vertices, cameras) = apartment()
        return floor, dict(vertices=vertices, cameras=cameras)
    if dataset != "zind":
        raise ValueError(f"No demo for {dataset}")

    path = Path(__file__).parent / "data/zind/demo_0629.npz"
    with np.load(path, allow_pickle=False) as data:
        floor = {key: data[key] for key in FIELDS}
        reference = dict(xy=data["reference_xy"], scale=float(data["scale"]),
                         is_row_gt=torch.from_numpy(data["is_row_gt"]))
    return floor, reference


def _apartment_captions(floor, initial, refined, vertices, cameras):
    # Direct XY distances in the anchored scene frame, without benchmark alignment.
    corners = floor["polygon_vertex_counts"][:len(ROOMS)].sum()

    def mean_cm(delta):
        return np.linalg.norm(delta, axis=1).mean() * DM_PER_UNIT * 10

    captions = {"Reference": f"{len(ROOMS)} rooms · {len(cameras)} cameras"}
    for name, (layout, poses) in (("Initial", initial), ("Refined", refined)):
        camera_error = mean_cm(poses - cameras)
        corner_error = mean_cm(layout[:corners] - vertices[:corners])
        captions[name] = f"Camera error {camera_error:.1f} cm · Corner error {corner_error:.1f} cm"
        print(f"{name} mean errors (cm)  cameras {camera_error:.1f}  room corners {corner_error:.1f}")
    return captions


def _zind_captions(floor, prediction, reference):
    """Measure the saved prediction with the same alignments as ZInD evaluation."""
    from badgr.evaluation.metrics import compute_camera_and_floorplan_errors
    from badgr.model.inputs import model_inputs

    start, conditions = model_inputs(floor, "zind")
    conditions.update(scale=reference["scale"], is_row_gt=reference["is_row_gt"])
    cm = reference["scale"] * 100
    captions = {"Reference": "ZInD 0629 · Floor 2 · 10 panoramas"}
    for name, xy in (("Initial", start.T.numpy()), ("Refined", prediction)):
        errors = compute_camera_and_floorplan_errors(
            xy, reference["xy"], conditions, n_max_vertex=CAPACITY["zind"][0],
        )
        if errors is None:
            captions[name] = "Alignment failed"
        else:
            camera = errors["pose_dist"].mean() * cm
            wall = errors["fp_dist_vis"].mean() * cm
            captions[name] = f"Cameras {camera:.2f} cm · Visible walls {wall:.2f} cm"
        print(name, captions[name])
    return captions


def save_preview(out, dataset, floor, reference):
    """Compare the saved prediction with the input and the held-out geometry."""
    from badgr.visualization.preview import save_comparison

    prediction = np.load(out / "demo.npy", allow_pickle=False)
    initial = floor["vertices_init"], floor["camera_translations_init"]
    offset = CAPACITY[dataset][0]

    def unpack(xy):
        return xy[:len(initial[0])], xy[offset:offset + len(initial[1])]

    refined = unpack(prediction)
    if dataset == "zind":
        target = unpack(reference["xy"])
        captions = _zind_captions(floor, prediction, reference)
    else:
        target = reference["vertices"], reference["cameras"]
        captions = _apartment_captions(floor, initial, refined, *target)
    save_comparison(
        out / "demo.png", floor["polygon_classes"], floor["polygon_vertex_counts"],
        {"Initial": initial, "Refined": refined, "Reference": target}, captions=captions,
    )
    print(f"Preview in {out / 'demo.png'}")
