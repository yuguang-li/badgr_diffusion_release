"""Sample camera positions and headings within floor plan rooms."""

import geopandas as gp
import numpy as np
from scipy.spatial import distance_matrix
from shapely.geometry import Polygon

from badgr.data.augmentation import rotate_layout_in_place
from badgr.geometry.primitives import Point2D, Pose


def _sample_position(room, part, min_distance, cached, rotation):
    """Pick a cached or random position, falling back to the whole room's centroid."""
    if cached is not None:
        if len(cached):
            xy = np.array(cached[np.random.randint(len(cached))])
            rotate_layout_in_place(xy, rotation)
            return xy[:2]
    else:
        polygon = Polygon(part.T) if part is not None else room
        points = gp.GeoSeries([polygon]).sample_points(20)[0].geoms
        # Partitions measure clearance from walls, whole rooms from corners.
        if part is not None:
            distances = np.array([polygon.exterior.distance(point) for point in points])
        else:
            candidates = np.array([[point.x, point.y] for point in points])
            distances = distance_matrix(np.array(room.boundary.xy).T, candidates).min(axis=0)
        valid = np.flatnonzero(distances > min_distance)
        if len(valid):
            point = points[valid[np.random.randint(len(valid))]]
            return point.x, point.y
    return room.centroid.coords[0]


def sample_camera_poses(rooms, gen_door, n_panos=None, room_partition=None, threshold_setup=None, pano_samples=None, rotation=None):
    """Sample one camera per partition or the requested count for an unpartitioned room."""
    cached = {}
    if pano_samples is not None and rotation is not None:
        for i, row in enumerate(pano_samples['n_poses_all'][:pano_samples['n_panos']]):
            count, room_index, part_index = row[:3]
            cached[room_index, part_index] = pano_samples['poses_all'][i, :min(int(count), 50)]

    poses = []
    for room_index, room in enumerate(rooms):
        kind = room['type_str'].lower()
        is_door = 'door' in kind
        if 'window' in kind or 'front' in kind or (is_door and not gen_door):
            continue
        polygon = Polygon(room['vertices'].numpy())
        left, bottom, right, top = polygon.bounds
        min_distance = min(min(right - left, top - bottom) / 10.0, 0.05)
        partitions = room_partition[room_index] if room_partition else None
        if partitions:
            min_distance = max(min_distance, 0.02)
            if is_door and threshold_setup:
                min_distance = max(threshold_setup['min_dist_room'] / threshold_setup['scale'], min_distance)
            samples = enumerate(partitions)
        else:
            if is_door and threshold_setup:
                min_distance = threshold_setup['min_dist_door'] / threshold_setup['scale']
            count = int(n_panos[room_index]) if n_panos and not is_door else 1
            if 'closet' not in kind:
                count = max(count, 1)
            samples = [(-1, None)] * count

        for part_index, part in samples:
            candidates = cached.get((room_index, part_index))
            x, y = _sample_position(polygon, part, min_distance, candidates, rotation)
            poses.append(Pose(Point2D(x, y), np.random.uniform(0, 360)))
    return poses
