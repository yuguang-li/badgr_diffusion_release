"""RPLAN room graphs, layout caches and training samples."""
import os
import random

import cv2 as cv
import numpy as np
import torch
from PIL import Image, ImageDraw
from shapely import geometry as gm
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from badgr.data.augmentation import rotate_layout_in_place
from badgr.data.floorplan_io import LayoutCacheBuilder, load_layout_cache
from badgr.data.layout_encoding import (
    encode_layout,
    group_rows_by_room,
    layout_fields,
    pad_layout_for_cameras,
)
from badgr.data.rplan.preprocessing import read_rplan_floorplan, remove_duplicate_corners
from badgr.geometry.doors import attach_doors_to_rooms, remove_overlapping_doors
from badgr.geometry.rooms import ROOM_CLASS_REVERSE, extract_room_polygons, orient_polygon_clockwise
from badgr.geometry.wall_topology import build_wall_topology
from badgr.simulation.scene import build_synthetic_training_scene


def create_rplan_dataloader(
        rplan_dir,
        config,
        batch_size=1,
        target_set=8,
        set_name='train',
        no_pose=False,
        small=False,
        this_range=None,
        npano_proom=None,
        drop_last=False
):
    """Yield batches of RPLAN layouts and conditioning tensors across epochs."""
    print(f"loading {set_name} of target set {target_set}")
    dataset = RPLANDataset(
        rplan_dir, set_name, target_set, config, no_pose=no_pose, small_set=small,
        this_range=this_range, npano_proom=npano_proom,
    )
    if not len(dataset) or (drop_last and len(dataset) < batch_size):
        raise ValueError(f"Only {len(dataset)} usable floor plans for batch size {batch_size}. "
                         "Check the split or reduce TRAIN_BATCH_SIZE.")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=drop_last
    )
    while True:
        yield from loader


def _prepare_rooms(source_rooms, max_vertices):
    """Normalize RPLAN contours and fit doors before encoding the retained polygons."""
    rooms = []
    for corners, room_type in source_rooms:
        if len(corners) > 32:
            break  # Legacy RPLAN caches stop at the first oversized polygon.
        if room_type > 10:
            room_type = {15: 11, 17: 12, 16: 13}[room_type]
        vertices = (corners.reshape(-1, 2) / 256.0 - 0.5) * 2
        if not gm.Polygon(vertices).is_valid:
            return []
        rooms.append(dict(vertices=torch.from_numpy(vertices), type=room_type, type_str=ROOM_CLASS_REVERSE[room_type]))
    if sum(len(room['vertices']) for room in rooms) > max_vertices:
        return []

    failed = attach_doors_to_rooms(rooms)
    _, overlapping = remove_overlapping_doors(rooms)
    removed = set(failed).union(overlapping)
    return [room for i, room in enumerate(rooms) if i not in removed]


class RPLANDataset(Dataset):
    """Prepare or load RPLAN layouts and sample cameras for each training floor."""

    def __init__(self, rplan_dir, set_name, target_set, config, no_pose=False,
                 small_set=False, this_range=None, npano_proom=None):
        super().__init__()

        self.prefix = ''
        base_dir = f'{rplan_dir}/rplan_json'
        self.set_name = set_name
        self.no_pose = no_pose
        self.org_graphs = []
        self.org_houses = []

        self.n_max_vertex = config.MODEL_PARAMS['n_max_vertex']
        self.n_max_pano = config.MODEL_PARAMS['n_max_pano']
        self.n_max_room = config.MODEL_PARAMS['n_max_room']
        self.n_max_corner_proom = config.MODEL_PARAMS['n_max_corner_per_room']
        self.num_coords = 2
        self.n_max_wall_group = 100
        self.npano_proom = npano_proom
        self.z_range = config.SIM_NOISE_PARAMS['camera_height']
        self.gen_pose_config = config.TRAIN_PARAMS['gen_pano']
        self.skip_idx = []

        self.poses_data = None

        cache_id = f'{target_set}_v2_{self.n_max_vertex}' + ('_small' if small_set else '')
        pk_path = f'{rplan_dir}/rplan_{set_name}_{cache_id}.pk'
        npz_path = f'{rplan_dir}/rplan_{cache_id}.npz'
        if os.path.exists(pk_path) and os.path.exists(npz_path):
            arrays, data = load_layout_cache(npz_path, pk_path, f'{rplan_dir}/rplan_{cache_id}', self.n_max_vertex)
            if len(arrays[0]) != len(data['graphs']):
                raise ValueError(f'Mismatched RPLAN caches in {rplan_dir}. Use a fresh directory for each split.')
        else:
            with open(f'{rplan_dir}/list.txt') as f:
                lines = f.readlines()
            print(f'{rplan_dir}/list.txt loaded')
            for line in tqdm(lines):
                name = line.strip()
                if not name.endswith('.json'):
                    continue
                file_name = f'{base_dir}/{name}'
                room_types, edges, _, edge_rooms = read_rplan_floorplan(file_name)
                room_count = sum(room_type not in (15, 17) for room_type in room_types)
                if self.set_name == 'train' and room_count == target_set:
                    continue
                if self.set_name == 'eval' and room_count != target_set:
                    continue

                graph_nodes, graph_edges, room_masks = self.build_graph(room_types, edges, edge_rooms)
                house = []
                for room_mask, room_type in zip(room_masks, graph_nodes):
                    resized = cv.resize(room_mask.astype(np.uint8), (256, 256), interpolation=cv.INTER_AREA)
                    contours, _ = cv.findContours(resized, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
                    corners = orient_polygon_clockwise(remove_duplicate_corners(contours[0]))
                    house.append([corners[:, 0, :], room_type])
                self.org_graphs.append(graph_edges)
                self.org_houses.append(house)

            cache = LayoutCacheBuilder()
            for index, (source_rooms, graph) in enumerate(tqdm(zip(self.org_houses, self.org_graphs), desc='processing dataset')):
                if this_range is not None and not this_range[0] <= index <= this_range[1]:
                    continue
                try:
                    rooms = _prepare_rooms(source_rooms, self.n_max_vertex)
                    encoded = encode_layout(
                        [(room['vertices'].numpy(), room['type']) for room in rooms], graph,
                        self.n_max_vertex, self.n_max_corner_proom, self.n_max_room,
                    )
                    if encoded is None:
                        continue
                    fields = layout_fields(encoded[0], self.n_max_corner_proom, self.n_max_room)
                    topology = build_wall_topology(rooms, fields)
                except Exception as exc:
                    print(f'Skipping {index}: {exc}')
                    continue
                cache.append(encoded, graph, topology)

            if not cache:
                raise ValueError(f'No usable floor plans in {rplan_dir}/list.txt for split {set_name}.')
            arrays, data = cache.save(npz_path, pk_path)

        self.houses, self.door_masks, self.self_masks, self.gen_masks = arrays
        self.graphs = data['graphs']
        self.lines_all = data['lines']
        self.ilines_all = data['ilines']
        self.wall_groups_all = data['wall_groups']
        self.line_junctions_all = data['line_junctions']
        print(f'Discovered {len(self.houses)} floor plans...')

    def __len__(self):
        return len(self.houses)

    def __getitem__(self, idx_orig):
        idx = idx_orig - 1 if idx_orig in self.skip_idx else idx_orig
        this_house = self.houses[idx]
        arr = this_house[:, :self.num_coords]

        cond = {
            'door_mask': self.door_masks[idx].astype(float, copy=False),
            'self_mask': self.self_masks[idx].astype(float, copy=False),
            'gen_mask': self.gen_masks[idx].astype(float, copy=False),

            **layout_fields(this_house, self.n_max_corner_proom, self.n_max_room),

            # Rotation must only affect this sample, including on repeated reads.
            'lines': self.lines_all[idx].copy(),
            'ilines': self.ilines_all[idx],
            'wall_groups': self.wall_groups_all[idx],
            'line_junctions': self.line_junctions_all[idx],
        }
        if not self.no_pose:
            arr, cond = pad_layout_for_cameras(arr, cond, n_max_pano=self.n_max_pano)

        rotation = 0
        if self.set_name == 'train':
            rotation = random.randint(0, 3)
            rotate_layout_in_place(arr, rotation)
            rotate_layout_in_place(cond['lines'], rotation)

        rooms = extract_room_polygons(arr, cond, self.prefix, n_max_vertex=self.n_max_vertex)

        panos_per_room = [self.npano_proom or (2 if len(room['vertices']) > 4 else 1) for room in rooms]
        build_synthetic_training_scene(
            arr, cond, rooms, idx=idx, n_max_vertex=self.n_max_vertex, n_max_wall_group=self.n_max_wall_group,
            panos_per_room=panos_per_room, gen_door=np.random.rand() < self.gen_pose_config['door_rate_floor'],
            scale=1.0, min_dist_door=0.00015, min_dist_room=0.0008,
            z_range=self.z_range, pose_cache=self.poses_data, rotation=rotation,
        )
        cond['row_groups'] = torch.tensor(group_rows_by_room(
            arr, cond, int(cond['n_panos']), rooms=rooms, camera_start=self.n_max_vertex,
        ))

        arr = np.transpose(arr, [1, 0])
        return arr.astype(float), cond

    def make_sequence(self, edges):
        """Trace connected edge endpoints into ordered polygon vertices."""
        polygons = []
        vertex = tuple(edges[0][:2])
        current_edge = 0
        visited = [0]
        sequence = [vertex]
        find_next = False
        while len(visited) < len(edges):
            if not find_next:
                if vertex == tuple(edges[current_edge][2:]):
                    vertex = tuple(edges[current_edge][:2])
                else:
                    vertex = tuple(edges[current_edge][2:])
                find_next = True
            else:
                # look for next edge
                for edge_index, edge in enumerate(edges):
                    if edge_index in visited:
                        continue
                    start, end = tuple(edge[:2]), tuple(edge[2:])
                    if vertex in (start, end):
                        vertex = end if vertex == start else start
                        visited.append(edge_index)
                        break

            # extract next sequence
            if vertex == sequence[-1]:
                polygons.append(sequence)
                for edge_index in range(len(edges)):
                    if edge_index not in visited:
                        vertex = tuple(edges[0][:2])
                        sequence = [vertex]
                        find_next = False
                        current_edge = edge_index
                        visited.append(edge_index)
                        break
            else:
                sequence.append(vertex)
        polygons.append(sequence)

        return polygons

    def build_graph(self, rms_type, fp_eds, eds_to_rms, out_size=64):
        """Return room labels, signed adjacency triples and rasterized room masks."""
        triples = []
        for first in range(len(rms_type)):
            for second in range(first + 1, len(rms_type)):
                adjacent = any(first in rooms and second in rooms for rooms in eds_to_rms)
                triples.append([first, 1 if adjacent else -1, second])

        # A shared edge is rasterized only for its first listed room.
        room_masks = []
        image_size = 256
        owners = np.zeros((out_size, out_size))
        for room_index, room_type in enumerate(rms_type):
            edges = np.array([fp_eds[i][:4] for i, rooms in enumerate(eds_to_rms) if rooms[0] == room_index])
            vertices = self.make_sequence(edges)[0]
            polygon = [(image_size * x, image_size * y) for x, y in vertices]
            if len(polygon) < 2:
                print("Empty room")
                exit(0)
            image = Image.new('L', (image_size, image_size))
            ImageDraw.Draw(image).polygon(polygon, fill='white')
            mask = np.asarray(image.resize((out_size, out_size))) > 0
            room_masks.append(mask.astype(np.uint8))
            if room_type not in (15, 17):
                owners[mask] = room_index + 1

        # Later rooms own overlapping pixels. Door masks stay independent.
        for room_index, room_type in enumerate(rms_type):
            if room_type not in (15, 17):
                room_masks[room_index] = (owners == room_index + 1).astype(float)
        return np.array(rms_type), np.array(triples), np.array(room_masks)
