"""Read the packed pose and polygon tables in v1 homes and trusted floor pickles."""
import pickle

import numpy as np


FORMAT = "badgr-homes-v1"
LAYOUT_FIELDS = frozenset({"vertices", "polygons", "adjacency", "wall_angles", "poses"})
FIELDS = LAYOUT_FIELDS | {"camera_height", "boundary_rows", "wall_id", "valid"}


def manifest_counts(row):
    return dict(num_vertices=row.get("vertices"), num_cameras=row.get("poses"), num_polygons=row.get("polygons"))


def read_pickle(path):
    floor = pickle.loads(path.read_bytes())
    return unpack(floor) if "polygons" in floor else floor


def unpack(floor):
    """Split v1 tables once, without silently renumbering polygon embeddings."""
    if floor.keys() not in (LAYOUT_FIELDS, FIELDS):
        raise ValueError("Unexpected or missing v1 floor fields")
    poses, polygons = floor["poses"], floor["polygons"]
    if poses.ndim != 2 or poses.shape[1] != 4:
        raise ValueError("Expected four values per camera pose")
    if polygons.ndim != 2 or polygons.shape[1] != 3 or polygons.dtype.kind != "i":
        raise ValueError("Expected three integers per polygon")
    if not np.array_equal(polygons[:, 0], np.arange(1, len(polygons) + 1)):
        raise ValueError("Expected consecutive polygon IDs starting at 1")
    arrays = dict(
        vertices_init=floor["vertices"],
        camera_translations_init=poses[:, :2],
        camera_rotations=poses[:, 2:],
        wall_angles_deg=floor["wall_angles"],
        polygon_vertex_counts=polygons[:, 2],
        polygon_classes=polygons[:, 1],
        polygon_adjacency=floor["adjacency"],
    )
    if "camera_height" in floor:
        arrays.update(
            camera_heights=floor["camera_height"],
            floor_boundary_rows=floor["boundary_rows"],
            column_to_wall=floor["wall_id"],
            valid_mask=floor["valid"],
        )
    return arrays
