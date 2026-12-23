"""FloorPlan60K training samples from processed plans or existing Zillow caches."""
import copy
import json
import os
import pickle
import random
import warnings

import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from badgr.data.augmentation import rotate_layout_in_place
from badgr.data.floorplan60k.preprocessing import prepare_floor
from badgr.data.floorplan_io import LayoutCacheBuilder, load_layout_cache, load_mmap_from_compressed
from badgr.data.layout_encoding import (
    encode_layout,
    layout_fields,
    pad_layout_for_cameras,
)
from badgr.geometry.rooms import extract_room_polygons, orient_polygon_clockwise
from badgr.geometry.wall_topology import build_wall_topology
from badgr.simulation.scene import build_synthetic_training_scene


def create_floorplan60k_dataloader(
        zillow_dir,
        binary,
        config,
        txt_path,
        batch_size=1,
        target_set=8,
        set_name='train',
        small=False,
        this_range=None,
        gen_door=True,
        drop_last=False
):
    """Yield batches of FloorPlan60K layouts and conditioning tensors across epochs."""
    print(f"loading {set_name} of target set {target_set}")
    dataset = FloorPlan60KDataset(
        zillow_dir, set_name, binary, target_set, config, txt_path, small_set=small,
        this_range=this_range, gen_door=gen_door,
    )
    if not len(dataset) or (drop_last and len(dataset) < batch_size):
        raise ValueError(f"Only {len(dataset)} usable plans for batch size {batch_size}. "
                         "Check the dataset or reduce TRAIN_BATCH_SIZE.")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=drop_last
    )
    while True:
        yield from loader


class FloorPlan60KDataset(Dataset):
    """Load FloorPlan60K layouts and generate synthetic panorama observations."""

    def __init__(self, zillow_dir, set_name, binary, target_set, config, txt_path,
                 small_set=False, this_range=None, gen_door=True):
        super().__init__()
        self.prefix = config.MODEL_PARAMS['prefix']
        base_dir = f'{zillow_dir}/clean'
        self.txt_path = txt_path if txt_path else os.path.join(zillow_dir, 'all_v2_300.txt')
        self.set_name = set_name
        self.binary = binary
        self.org_graphs = []
        self.org_houses = []
        self.org_scales = []
        self.scales = []
        self.poses_data = None
        self.n_max_vertex = config.MODEL_PARAMS['n_max_vertex']
        self.n_max_pano = config.MODEL_PARAMS['n_max_pano']
        self.n_max_corner_proom = config.MODEL_PARAMS['n_max_corner_per_room']
        self.n_max_room = config.MODEL_PARAMS['n_max_room']
        self.num_coords = 2
        self.n_max_wall_group = 100
        self.scale_buffer = config.MODEL_PARAMS['scale_buffer']
        self.z_range = config.SIM_NOISE_PARAMS['camera_height']
        self.gen_door = gen_door
        self.skip_idx = []

        stem = f'{zillow_dir}/zillow_{set_name}_{target_set}_v2'
        suffix = '_small' if small_set else ''
        pk_path = f'{stem}_300{suffix}.pk'
        npz_path = f'{stem}_300{suffix}.npz'
        if os.path.exists(pk_path) and os.path.exists(npz_path):
            dir_npy = stem + suffix
            pano_npz_path = f'{stem}_300_panos.npz'
            if os.path.isfile(pano_npz_path):
                print(f'Loading {pano_npz_path}')
                self.poses_data = load_mmap_from_compressed(pano_npz_path, {'n_panos', 'n_poses_all', 'poses_all'}, dir_npy)
            arrays, data = load_layout_cache(npz_path, pk_path, dir_npy, self.n_max_vertex)
            n_floors = len(arrays[0])
            if len(data['scales']) < n_floors:
                raise ValueError(f"Missing floor scales in {pk_path}. Check the cache files.")
            if len(data['scales']) > n_floors:
                warnings.warn(
                    f"Legacy FloorPlan60K cache has {len(data['scales'])} scales for {n_floors} plans. "
                    "Using the original indexing. Rebuild from clean/ in a fresh directory "
                    "to align scales with retained floors."
                )

            skip_file = os.path.join(zillow_dir, 'zillow_skip_ids.json')
            if os.path.isfile(skip_file):
                with open(skip_file) as f:
                    self.skip_idx = json.load(f)['ids']
        else:
            self.guids = []
            with open(self.txt_path, 'r') as f:
                lines = f.readlines()

            print(f'{self.txt_path} loaded')
            for line in tqdm(lines):
                file, fsid = line.split('\n')[0].split(',')
                if not file.endswith('.pk'):
                    continue
                with open(os.path.join(base_dir, file), 'rb') as fb:
                    tour_data = pickle.load(fb)

                guid = tour_data['id']
                prepared = prepare_floor(
                    tour_data['fs'][fsid], scale_buffer=self.scale_buffer,
                    max_corners=self.n_max_corner_proom, max_rooms=self.n_max_room,
                )
                if prepared is None:
                    continue
                rooms, scale_up, edges_graph = prepared

                self.org_houses.append(rooms)
                self.org_scales.append(scale_up)
                self.org_graphs.append(edges_graph)
                self.guids.append(guid)

                if len(self.org_houses) > 30 and small_set:
                    break

            cache = LayoutCacheBuilder()
            npanos_proom = []
            room_partitions = []
            for index, (source_rooms, graph) in enumerate(tqdm(zip(self.org_houses, self.org_graphs), desc='processing dataset')):
                if this_range is not None and not this_range[0] <= index <= this_range[1]:
                    continue
                for room in source_rooms:
                    room[0] = orient_polygon_clockwise(room[0])
                encoded = encode_layout(
                    source_rooms, graph, self.n_max_vertex, self.n_max_corner_proom, self.n_max_room
                )
                if encoded is None:
                    continue
                fields = layout_fields(encoded[0], self.n_max_corner_proom, self.n_max_room)
                rooms = extract_room_polygons(encoded[0], fields, '', n_max_vertex=self.n_max_vertex)
                try:
                    topology = build_wall_topology(rooms, fields)
                except Exception:
                    print('Junction error:', self.guids[index])
                    continue

                cache.append(encoded, graph, topology)
                # Keep all metadata aligned with the floors that survived the geometry checks.
                self.scales.append(float(self.org_scales[index]))
                npanos_proom.append([room[2] for room in source_rooms])
                room_partitions.append([[part[1] for part in room[3]] for room in source_rooms])

            if not cache:
                raise ValueError(f"No usable FloorPlan60K plans in {self.txt_path}.")
            arrays, data = cache.save(
                npz_path, pk_path, room_partitions=room_partitions, npanos_proom=npanos_proom, scales=self.scales
            )

        self.houses, self.door_masks, self.self_masks, self.gen_masks = arrays
        self.graphs = data['graphs']
        self.lines_all = data['lines']
        self.ilines_all = data['ilines']
        self.wall_groups_all = data['wall_groups']
        self.line_junctions_all = data['line_junctions']
        self.npanos_proom = data['npanos_proom']
        self.room_partitions = data['room_partitions']
        self.scales = data['scales']
        print(f'Discovered {len(self.houses)} floor plans...')

    def __len__(self):
        return len(self.houses)

    def __getitem__(self, idx_orig):
        idx = idx_orig + 1 if idx_orig in self.skip_idx else idx_orig
        if idx in self.skip_idx:
            idx += 1
        this_house = self.houses[idx]
        arr = this_house[:, :self.num_coords]

        cond = {
            'door_mask': self.door_masks[idx],
            'self_mask': self.self_masks[idx],
            'gen_mask': self.gen_masks[idx],

            **layout_fields(this_house, self.n_max_corner_proom, self.n_max_room),

            'lines': self.lines_all[idx].copy(),
            'ilines': self.ilines_all[idx].copy(),
            'wall_groups': self.wall_groups_all[idx].copy(),
            'line_junctions': self.line_junctions_all[idx].copy(),
        }

        arr, cond = pad_layout_for_cameras(arr, cond, n_max_pano=self.n_max_pano)

        rotation = 0
        this_room_partitions = self.room_partitions[idx]
        if self.set_name in ('train', 'eval'):
            rotation = random.randint(0, 3)
            this_room_partitions = copy.deepcopy(this_room_partitions)

            rotate_layout_in_place(arr, rotation)
            rotate_layout_in_place(cond['lines'], rotation)
            for parts in this_room_partitions:
                for part in parts:
                    rotate_layout_in_place(part.T, rotation)

        rooms = extract_room_polygons(arr, cond, self.prefix, n_max_vertex=self.n_max_vertex)

        build_synthetic_training_scene(
            arr, cond, rooms, idx=idx, n_max_vertex=self.n_max_vertex, n_max_wall_group=self.n_max_wall_group,
            panos_per_room=self.npanos_proom[idx], gen_door=self.gen_door, room_partition=this_room_partitions,
            scale=self.scales[idx], min_dist_door=0.15, min_dist_room=0.8,
            z_range=self.z_range, pose_cache=self.poses_data, rotation=rotation,
        )

        if not self.binary:
            return arr.T.astype(float), cond

        quantized = ((arr + 1) * 128).astype(int)
        bits = np.array([get_bin(x, 8) + get_bin(y, 8) for x, y in quantized])
        bits[bits == 0] = -1
        return bits.T.astype(float), cond


def get_bin(x, z):
    """Encode a quantized coordinate as at least z binary digits, most significant first."""
    return [int(bit) for bit in format(x, 'b').zfill(z)]
