"""Points, line segments and camera poses in the floor plane."""

from typing import NamedTuple

import numpy as np


class Point2D(NamedTuple):
    """Represent an XY point in the floor plane."""

    x: float
    y: float

    def dist_to_origin(self):
        """Return the Euclidean distance to the origin."""
        return np.sqrt(self.x * self.x + self.y * self.y)

    def dist_to(self, pt_new):
        """Return the Euclidean distance to another point."""
        return np.sqrt((self.x - pt_new.x) ** 2 + (self.y - pt_new.y) ** 2)


class Line2D(NamedTuple):
    """Represent a directed line segment by its endpoints."""

    pt1: Point2D
    pt2: Point2D

    @classmethod
    def from_list(cls, coords: np.ndarray):
        """Build a segment from the four coordinates of two endpoints."""
        start, end = coords.reshape(2, 2)
        return cls(Point2D(*start), Point2D(*end))

    def length(self):
        """Return the length of the line segment."""
        return np.linalg.norm(np.array(self.pt1) - np.array(self.pt2))

    def angle(self, positive_only=True) -> float:
        """Return the direction from the second endpoint to the first in degrees."""
        angle = np.rad2deg(np.arctan2(self.pt1.y - self.pt2.y, self.pt1.x - self.pt2.x))

        if positive_only:
            if angle < 0:
                angle = 360 + angle

        return angle


class Pose:
    """Store a camera position and rotation in degrees."""

    def __init__(self, position: Point2D, rotation: float):
        self.position = position
        self.rotation = rotation

    def to_array(self):
        """Return the camera coordinates followed by its rotation in degrees."""
        return np.array([self.position.x, self.position.y, self.rotation])


ORIGIN_POSE = Pose(position=Point2D(x=0.0, y=0.0), rotation=0.0)


def dist_point_segment(line: Line2D, point: Point2D, clamp=True):
    """Measure distance to a line segment, or its infinite line when clamp is false."""
    return point.dist_to(get_nearest_point(line, point, clamp=clamp))


def get_nearest_point(line: Line2D, point: Point2D, clamp=True):
    """Project a point onto a line and optionally clamp it to the segment."""
    x1, y1 = line.pt1
    x2, y2 = line.pt2
    x3, y3 = point

    px = x2 - x1
    py = y2 - y1

    length_squared = float(px * px + py * py)
    if length_squared == 0:
        return line.pt1
    u = ((x3 - x1) * px + (y3 - y1) * py) / length_squared
    if clamp:
        u = max(0, min(u, 1))

    x = x1 + u * px
    y = y1 + u * py

    return Point2D(x, y)
