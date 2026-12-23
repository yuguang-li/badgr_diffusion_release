"""A synthetic two-camera room for trying inference without benchmark files."""
import numpy as np


def room():
    # Intersect 512 horizontal rays per camera with the left, top, right and bottom walls.
    x, y = np.array([[-.27, .24], [-.1, .08]])
    yaw = np.array([.17, -.37])
    rays = yaw[:, None] + np.arange(512) * (2 * np.pi / 512)
    dx, dy = np.sin(rays), np.cos(rays)
    distances = np.stack((x + .6, .42 - y, .6 - x, .42 + y), axis=1)
    directions = np.stack((-dx, dy, dx, -dy), axis=1)
    depths = distances[:, :, None] / directions.clip(min=1e-10)
    heights = np.full(2, .2)
    rows = 255 * (1 - np.arctan2(depths.min(axis=1), heights[:, None]) / np.pi)

    # Perturb the starting walls and second pose, keeping the first camera as the anchor.
    return dict(
        vertices_init=np.array([[-.65, -.39], [-.65, .48], [.55, .48], [.55, -.39]]),
        camera_translations_init=np.column_stack((x + [0, .04], y - [0, .05])),
        camera_rotations=np.column_stack((np.sin(yaw), np.cos(yaw))),
        camera_heights=heights,
        wall_angles_deg=np.array([0., 90., 180., 270.]),
        polygon_vertex_counts=np.array([4]),
        polygon_classes=np.array([3]),
        polygon_adjacency=np.array([[True]]),
        floor_boundary_rows=rows,
        column_to_wall=depths.argmin(axis=1),
        valid_mask=np.ones_like(rows, dtype=bool),
    )


def save_preview(out, camera_offset):
    from badgr.visualization.preview import save_refinement

    prediction = np.load(out / "demo.npy", allow_pickle=False)
    save_refinement(out / "demo.png", room(), prediction, camera_offset)
    print(f"Preview in {out / 'demo.png'}")
