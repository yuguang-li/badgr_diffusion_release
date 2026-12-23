"""CVPR floor-plan comparisons for benchmark runs and training."""
from matplotlib.figure import Figure

from badgr.model.inputs import decode_polygons
from badgr.visualization.floorplan import plot_rooms_cvpr


def save_comparison(path, polygon_classes, vertex_counts, panels, *, captions=None):
    """Render named (vertices, camera positions) pairs with shared spatial limits."""
    figure = Figure(figsize=(8 * len(panels), 8), layout="compressed")
    axes = figure.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)[0]
    for ax, (title, (vertices, cameras)) in zip(axes, panels.items()):
        rooms = []
        start = 0
        for room_type, count in zip(polygon_classes, vertex_counts, strict=True):
            end = start + int(count)
            rooms.append(dict(type=int(room_type), vertices=vertices[start:end]))
            start = end
        plot_rooms_cvpr(ax, rooms, cameras)
        if captions is None:
            ax.set_title(title, fontsize=16, pad=8)
        else:
            ax.set_title(title, fontsize=23, weight="semibold", pad=26)
            ax.text(.5, 1, captions[title], transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=17, color="#435269")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.06)


def save_refinement(path, floor, prediction, camera_offset):
    translations = floor["camera_translations_init"]
    cameras = prediction[camera_offset:camera_offset + len(translations)]
    save_comparison(path, floor["polygon_classes"], floor["polygon_vertex_counts"], {
        "Initial": (floor["vertices_init"], translations),
        "Refined": (prediction, cameras),
    })


def save_training_preview(path, cond, camera_offset, noisy, estimate, target):
    """Use the first training example's unpadded geometry from this forward pass."""
    types = cond["room_types"][0, :camera_offset]
    count = int(types.sum())
    _, polygon_classes, vertex_counts, _ = decode_polygons(cond["room_indices"][0, :count], types[:count])
    cameras = slice(camera_offset, camera_offset + int(cond["n_panos"][0]))
    panels = {}
    for title, sample in (("Noisy input", noisy), ("Estimate", estimate), ("Ground truth", target)):
        xy = sample.T.cpu().numpy()
        panels[title] = (xy[:count], xy[cameras])
    save_comparison(path, polygon_classes, vertex_counts, panels)
