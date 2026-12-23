"""Plot top-down floor plans and camera poses for the shared previews."""

import numpy as np
import torch
from shapely.geometry import Polygon

from badgr.data.constants import ID_COLOR


def plot_rooms_cvpr(ax, rooms, panos=None, *, pano_numbers=False, orders=None, is_pose_gt=None,
                    rotate_angle=0, pano_colors=None):
    """Draw the paper's floor plan on a standalone or shared comparison axis."""
    room_fill = (1, 248/255, 231/255, 0.4)
    door_fill = (1, 215/255, 0, 0.4)
    fill_colors = {11: door_fill, 12: door_fill, 14: (1, 1, 1, 0.4)}
    rad = np.radians(rotate_angle)
    rotation = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])

    def rotated(points):
        if torch.is_tensor(points):
            points = points.detach().cpu().numpy()
        return np.asarray(points)[:, :2] @ rotation

    ax.set_aspect("equal")
    ax.set_axis_off()
    for room in rooms:
        room_type = int(room["type"])
        if room_type == 13:  # Windows are omitted in the paper.
            continue
        vertices = rotated(room["vertices"])
        if len(vertices) == 2:
            ax.plot(*vertices.T, color=ID_COLOR.get(room_type, "black"), zorder=1)
            continue
        x, y = Polygon(vertices).exterior.xy
        ax.fill(x, y, color=fill_colors.get(room_type, room_fill), zorder=1)
        ax.plot(x, y, color="black", zorder=1, linewidth=1.5)

    if panos is None or len(panos) == 0:
        return
    for i, (x, y) in enumerate(rotated(panos)):
        order = orders[i] if orders is not None else i
        color = "green" if is_pose_gt is not None and is_pose_gt[i] else "red"
        highlighted = pano_colors is not None and order in pano_colors
        if highlighted:
            color = np.asarray(pano_colors[order]) / 255
        if pano_numbers:
            ax.text(x, y, str(order), color=color, fontsize=24)
        ax.plot(x, y, color=color, marker="*" if highlighted else "o", zorder=2,
                markersize=20 if highlighted else 8)
