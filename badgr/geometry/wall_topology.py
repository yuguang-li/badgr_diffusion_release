"""Merge room walls, group shared walls and find junctions between wall segments."""

import networkx as nx
import numpy as np
import torch
from scipy.spatial import distance_matrix

from badgr.geometry.transforms import to_range
from badgr.geometry.walls import build_walls_from_rooms, generate_wall_params_tensor, map_wall_edges_to_vertex_indices


def build_wall_topology(rooms, cond):
    """Return merged segments, source vertex indices, shared wall groups and junctions."""
    lines, edges = build_walls_from_rooms(rooms)
    vertices = map_wall_edges_to_vertex_indices(edges, cond)
    merged, kept = merge_parallel_walls(lines)
    return merged, [vertices[i] for i in kept], group_walls(merged), get_junctions(merged)


def wall_pairs_by_vertex(connections):
    """Pair the incoming and outgoing wall at each vertex, preserving zero padding."""
    edges = torch.as_tensor(connections, dtype=torch.long)
    pairs = torch.zeros_like(edges)
    starts, ends = edges[edges.ne(0).any(dim=1)].unbind(dim=1)
    # Each wall takes the index of its starting vertex.
    pairs[ends, 0] = starts
    pairs[starts, 1] = starts
    return pairs


def _wall_params(lines):
    segments = torch.as_tensor(lines)
    return generate_wall_params_tensor(segments[None, :, :2], segments[None, :, 2:])[0].numpy()


def get_junctions(lines):
    """Find the two ordered wall pairs at the start and end of each directed segment."""
    if not len(lines):
        return []
    distances = distance_matrix(lines[:, 2:], lines[:, :2])
    np.fill_diagonal(distances, np.inf)
    following = distances.argmin(axis=1)
    previous = distances.argmin(axis=0)
    # Each endpoint must be the closest match in both directions.
    indices = np.arange(len(lines))
    if (distances[indices, following] >= 1e-4).any() or not np.array_equal(previous[following], indices):
        raise ValueError("Wall segments do not form closed loops with unique junctions")
    return [[(previous[i], i), (i, following[i])] for i in range(len(lines))]


def merge_parallel_walls(lines):
    """Join consecutive collinear segments and retain the first index of each run."""
    angles = _wall_params(lines)[:, 0]
    junctions = get_junctions(lines)
    following = np.array([end[1] for _, end in junctions], dtype=int)
    difference = to_range(angles - angles[following], [-180, 180])
    parallel = np.abs(difference) < 1e-4

    keep = np.ones(len(lines), dtype=bool)
    keep[following[parallel]] = False
    kept = np.flatnonzero(keep)
    merged = lines[kept].copy()
    for row, first in enumerate(kept):
        last = first
        while parallel[last]:
            last = following[last]
        merged[row, 2:] = lines[last, 2:]
    return merged, kept.tolist()


def group_walls(lines):
    """Group overlapping segments on opposite sides of the same wall."""
    angles, offsets = _wall_params(lines).T
    left, right = np.triu_indices(len(lines), k=1)
    difference = to_range(angles[left] - angles[right], [0, 360])
    opposite = (np.abs(difference - 180) < 1e-6) & (np.abs(offsets[left] + offsets[right]) < 2e-2)
    left, right = left[opposite], right[opposite]

    # Project endpoints onto a common direction, independent of traversal order.
    radians = np.deg2rad(angles % 180)
    direction = np.column_stack((np.sin(radians), np.cos(radians)))
    start = (lines[:, :2] * direction).sum(axis=1)
    end = (lines[:, 2:] * direction).sum(axis=1)
    low, high = np.minimum(start, end), np.maximum(start, end)
    overlap = np.minimum(high[left], high[right]) - np.maximum(low[left], low[right])
    shared = overlap > 1e-2

    graph = nx.Graph()
    graph.add_nodes_from(range(len(lines)))
    graph.add_edges_from(zip(left[shared], right[shared]))
    return [list(group) for group in nx.connected_components(graph) if len(group) > 1]
