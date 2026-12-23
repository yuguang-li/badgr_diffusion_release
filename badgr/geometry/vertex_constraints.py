"""Index shared vertex coordinates and runs of oblique walls."""
import numpy as np

from badgr.geometry.transforms import to_range


def build_vertex_constraints(counts, length, *, angles, vertices=None):
    """Build vertex sharing and oblique runs for manh_xy_mapping.

    Benchmark files store outgoing wall angles. Training uses the original
    vertices to classify edges and the rendered angles for their directions.
    """
    free = np.zeros((length, 2))
    shared = np.full((length, 2), np.nan)
    vectors = np.full((length, 6), np.nan)
    prev = np.empty(sum(counts), dtype=np.int64)
    for end, count in zip(np.cumsum(counts), counts):
        rows = np.arange(end - count, end)
        previous = np.roll(rows, 1)
        prev[rows] = previous
        if vertices is None:
            incoming = angles[previous] % 180
            horizontal = abs(incoming - 90) < 3
            vertical = np.minimum(incoming, 180 - incoming) < 3
        else:
            delta = vertices[rows] - vertices[previous]
            degrees = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
            horizontal = abs(to_range(degrees, (-90, 90))) < 3
            vertical = abs(to_range(degrees + 90, (-90, 90))) < 3
        if count == 2:
            horizontal[0] = vertical[0] = False
        for mask, axis in ((horizontal, 0), (vertical, 1)):
            free[rows[mask], axis] = 1
            shared[rows[mask], 1-axis] = previous[mask]
            shared[previous[mask], 1-axis] = rows[mask]
        oblique = np.flatnonzero(~(horizontal | vertical))
        if not len(oblique):
            continue
        selected = rows[oblique]
        free[selected] = 1
        vectors[selected, 2] = previous[oblique]
        vectors[selected, 5] = np.roll(rows, -1)[oblique]
        groups = np.split(oblique, np.flatnonzero(np.diff(oblique) != 1) + 1)
        if len(groups) > 1 and oblique[0] == 0 and oblique[-1] == count - 1:
            groups = groups[1:-1] + [np.r_[groups[-1], groups[0]]]
        for group in groups:
            vectors[rows[group], 3] = np.flatnonzero(np.isnan(shared[rows[group[-1]]]))[0]
            vectors[rows[group], 4] = previous[group[0]]
        if len(oblique) == count:
            vectors[rows, 4] = rows[0]
            vectors[rows[0]] = np.nan
            vectors[rows[-1], 3:5] = np.nan
    # Each constrained vertex follows its incoming wall.
    active = np.isfinite(vectors[:, 2])
    radians = np.deg2rad(angles[vectors[active, 2].astype(int)])
    vectors[active, :2] = np.stack([np.sin(radians), np.cos(radians)], 1)
    return prev, free, shared, vectors
