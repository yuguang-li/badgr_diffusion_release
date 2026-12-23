"""Original ZInD observations and camera initialization. Released inputs use badgr.data.floorplan_io."""
import json
import os
import pickle

import numpy as np
import torch
from shapely.geometry import Point, Polygon
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from badgr.data.layout_encoding import (
    encode_layout,
    group_rows_by_room,
    layout_fields,
    pad_layout_for_cameras,
    set_layout_conditions,
)
from badgr.data.room_preprocessing import build_room_graph, define_room_name, scale_floor
from badgr.data.zind.initialization import initialize_zind_layout, remove_rooms_by_id
from badgr.data.zind.observations import gather_external_inputs, load_zind_vanishing_points
from badgr.geometry.doors import reattach_doors
from badgr.geometry.rooms import extract_room_polygons
from badgr.geometry.wall_topology import wall_pairs_by_vertex
from badgr.planar_ba.inputs import generate_raw_sample_batch


def create_zind_dataloader(
        zillow_dir,
        config,
        txt_path,
        version_config,
        batch_size=1,
        set_name='train',
        this_range=None,
):
    """Yield batches assembled from the original ZInD observations."""
    dataset = ZInDDataset(
        zillow_dir, set_name, config, txt_path, version_config, this_range=this_range,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=False
    )
    while True:
        yield from loader


class ZInDDataset(Dataset):
    """Pair ZInD room layouts with the original panorama and co-visibility observations."""

    def __init__(self, zillow_dir, set_name, config, txt_path, version_config,
                 this_range=None, use_corner_v2=False, specific_ids=None, use_vp_preds=False):
        super().__init__()
        self.prefix = config.MODEL_PARAMS['prefix']
        base_dir = f'{zillow_dir}/clean'
        self.zillow_dir = zillow_dir
        self.txt_path = txt_path
        self.version_config = version_config
        self.use_corner_v2 = use_corner_v2
        self.set_name = set_name
        self.edge_lookups = []
        self.scales = []
        self.scales_out = []
        self.roomids_del = []
        self.n_max_vertex = config.MODEL_PARAMS['n_max_vertex']
        self.n_max_pano = config.MODEL_PARAMS['n_max_pano']
        self.n_max_corner_proom = config.MODEL_PARAMS['n_max_corner_per_room']
        self.n_max_room = config.MODEL_PARAMS['n_max_room']
        self.num_coords = 2
        self.scale_buffer = config.MODEL_PARAMS['scale_buffer']
        self.use_vp_preds = use_vp_preds

        specific_fsids = {floor_id.split('_')[-1] for floor_id in (specific_ids or ())}

        houses, door_masks, self_masks, gen_masks = [], [], [], []
        self.graphs = []
        self.panos_proom = []
        self.room_partitions = []
        self.edge_invalid_all = []
        self.guids = []
        index = -1
        with open(self.txt_path, 'r') as f:
            lines = f.readlines()

        print(f'{self.txt_path} loaded')
        for line in tqdm(lines):
            file, fsid = line.split('\n')[0].split(',')
            if specific_fsids and fsid not in specific_fsids:
                continue
            if not file.endswith('.pk'):
                continue

            with open(os.path.join(base_dir, file), 'rb') as fb:
                tour_data_clean = pickle.load(fb)

            guid = tour_data_clean['guid']
            i_zind = tour_data_clean['id']
            # Preserve the original tour cutoff for this split.
            if int(i_zind) >= 1538:
                continue
            floor = tour_data_clean['fs'][fsid]
            if floor['curve']:
                continue

            floor_map_path = os.path.join(version_config.json_dir, f"{guid}.json")
            with open(floor_map_path, "r") as f:
                floor_map = json.load(f)
            has_floor_scale = any(shape['scale'] != 1.0 for shape in floor_map['floor_shapes'].values())

            edges_graph, door_ids, roomids_del = build_room_graph(floor)
            room_names = define_room_name(floor)
            new_floor, scale_up = scale_floor(floor, buffer=self.scale_buffer)
            scale_up_out = scale_up if has_floor_scale else scale_up * 3.5
            pano_poses = [pano['pose'] for pano in new_floor['ps']]
            pano_info = [(pano['order'], pano['panoid']) for pano in new_floor['ps']]

            rooms = []
            new_lookups = {}
            for i_room, room in enumerate(new_floor['rs']):
                vertices = room['vertices'].numpy()
                room_type = room_names[i_room]
                panos = find_panos_inside(vertices, pano_poses, pano_info)
                polygon_id = f'r-{i_room}'
                for i in range(len(vertices)):
                    key = (room['id'], i)
                    new_lookups[key] = (len(rooms), i, len(new_lookups))
                if polygon_id in roomids_del:
                    continue
                rooms.append([vertices, room_type, panos, room['prts']])
            if not rooms:
                continue
            n_max_room_corners = max(len(room[0]) for room in rooms)

            wf_types = [('ds', 12), ('ws', 13), ('os', 14)]
            for [wf_type, type_code] in wf_types:
                for iwf, wf in enumerate(new_floor[wf_type]):
                    vertices = wf['vertices'].numpy()
                    room_type = type_code
                    panos = find_panos_inside(vertices, pano_poses, pano_info)
                    polygon_id = f'{wf_type[:1]}-{iwf}'
                    if polygon_id in door_ids and polygon_id.startswith('d'):
                        room_type = 11
                    for i in range(len(vertices)):
                        key = (wf['id'], i)
                        new_lookups[key] = (len(rooms), i, len(new_lookups))
                    if polygon_id in roomids_del:
                        continue
                    rooms.append([vertices, room_type, panos, []])

            if n_max_room_corners >= self.n_max_corner_proom or len(rooms) > self.n_max_room - 2:
                continue
            index += 1
            if this_range is not None and not this_range[0] <= index <= this_range[1]:
                continue

            encoded = encode_layout(rooms, edges_graph, self.n_max_vertex, self.n_max_corner_proom, self.n_max_room)
            if encoded is None:
                continue
            layout, door_mask, self_mask, gen_mask = encoded
            houses.append(layout)
            door_masks.append(door_mask)
            self_masks.append(self_mask)
            gen_masks.append(gen_mask)
            self.graphs.append(edges_graph)
            self.panos_proom.append([room[2] for room in rooms])
            self.room_partitions.append([[part[1] for part in room[3]] for room in rooms])
            edge_invalid = []
            for vertices, room_type, *_ in rooms:
                if room_type == 12:
                    edge_invalid.extend([1, 0, 1, 0])
                elif room_type == 13:
                    edge_invalid.extend([1, 1, 1, 1])
                else:
                    edge_invalid.extend([0] * len(vertices))
            self.edge_invalid_all.append(np.pad(np.asarray(edge_invalid, dtype=float),
                                                (0, self.n_max_vertex - len(edge_invalid))))
            self.guids.append([i_zind, guid, fsid, floor['floor_number']])
            self.scales.append(float(scale_up))
            self.scales_out.append(float(scale_up_out))
            self.edge_lookups.append({key: new_lookups[val] for key, val in floor['lookups'].items()})
            self.roomids_del.append(roomids_del)

        self.floors = np.stack(houses)
        self.door_masks = np.stack(door_masks)
        self.self_masks = np.stack(self_masks)
        self.gen_masks = np.stack(gen_masks)
        self.vps_all = load_zind_vanishing_points(version_config.vanishing_angles_path) if use_vp_preds else {}

    def __len__(self):
        return len(self.floors)

    def __getitem__(self, idx, n_sample_proom=1, remove_redundant_rooms=False, remove_window=False, remove_door=False, remove_unoccupied=False, roomids_picked=None, does_reattach_doors=False, use_corner_v2=None):
        this_floor = self.floors[idx]
        arr = this_floor[:, :self.num_coords]

        cond = {
            'door_mask': self.door_masks[idx],
            'self_mask': self.self_masks[idx],
            'gen_mask': self.gen_masks[idx],
            **layout_fields(this_floor, self.n_max_corner_proom, self.n_max_room),
        }

        arr, cond = pad_layout_for_cameras(arr, cond, n_max_pano=self.n_max_pano)

        rooms = extract_room_polygons(arr, cond, self.prefix, n_max_vertex=self.n_max_vertex)

        if use_corner_v2 is None:
            use_corner_v2 = self.use_corner_v2

        [i_zind, guid, fsid, floor_number] = self.guids[idx]

        bundle, floor_covis = gather_external_inputs(
            self.zillow_dir, self.version_config, self.panos_proom, self.edge_lookups,
            self.roomids_del, i_zind, guid, fsid, floor_number, idx, use_corner_v2)
        if bundle is None:
            return None, None, None

        covis_isem_data = bundle['covis_isem_data']
        panoids = bundle['panoids']
        pano_orders = bundle['pano_orders']
        pred_boundary = bundle['pred_boundary']
        vis_boundary_per_pano = bundle['vis_boundary_per_pano']
        iseg_per_pano = bundle['iseg_per_pano']
        covis_data = {
            'floor_covis': floor_covis,
            'scales': bundle['scales'],
            'local_walls': covis_isem_data['panos'],
            'edge_lookups': self.edge_lookups[idx],
        }

        arr_new, samples_ba, new_cond_fields, id_rooms_unused = initialize_zind_layout(
            arr, cond, rooms=rooms, scale=self.scales[idx],
            n_max_vertex=self.n_max_vertex,
            panos=self.panos_proom[idx],
            room_partition=self.room_partitions[idx],
            n_sample_proom=n_sample_proom,
            covis_data=covis_data,
            graphs=self.graphs[idx],
            fsid=fsid,
            vps=self.vps_all[str(int(i_zind))] if self.use_vp_preds else None,
            remove_window=remove_window,
            remove_door=remove_door,
            remove_unoccupied=remove_unoccupied,
            roomids_picked=roomids_picked
        )

        if arr_new is None:
            return None, None, None

        if does_reattach_doors:
            arr_new = reattach_doors(arr, arr_new, cond)

        n_panos = samples_ba['poses_tensor'].shape[1]
        row_groups = group_rows_by_room(arr, cond, n_panos, rooms=rooms, camera_start=self.n_max_vertex)

        panoids_picked = samples_ba['panoids_picked']
        indices = [panoids.index(it) for it in panoids_picked]
        pano_orders = [pano_orders[camera_index] for camera_index in indices]
        pred_boundary = pred_boundary[indices]
        vis_boundary_per_pano = vis_boundary_per_pano[indices]
        iseg_per_pano = iseg_per_pano[indices]

        cond.update(new_cond_fields)
        raw_samples_batch = generate_raw_sample_batch([samples_ba], self.n_max_pano, self.n_max_vertex)
        [poses_global, wall_params, z_cam, n_panos, poses_global_pred, wall_params_pred, is_row_gt] = raw_samples_batch

        cond['poses_global'] = poses_global[0]
        cond['poses_global_pred'] = poses_global_pred[0]
        cond['wall_params'] = wall_params[0]
        cond['wall_params_pred'] = wall_params_pred[0]
        cond['z_cam'] = z_cam[0] / self.scales[idx]
        cond['scale_out'] = self.scales_out[idx]
        cond['scale'] = self.scales[idx]
        cond['pano_orders'] = torch.tensor(pano_orders)
        cond['n_panos'] = torch.tensor(n_panos[0])
        cond['i_intersections'] = wall_pairs_by_vertex(cond['connections'][:self.n_max_vertex])
        cond['src_key_padding_mask'][(self.n_max_vertex + 1):(self.n_max_vertex + n_panos[0])] = 0
        cond['n_vertex'] = int(cond['i_intersections'].any(dim=1).sum())
        cond['n_non_window'] = torch.tensor(np.max(np.where(np.where(cond['room_types'][:self.n_max_vertex, :])[1] != 13)[0])) + 1
        cond['idx'] = torch.tensor(idx)
        cond['row_groups'] = torch.tensor(row_groups)

        cond['pred_boundary'] = pred_boundary
        cond['label'] = iseg_per_pano
        cond['vis_boundary_per_pano'] = vis_boundary_per_pano

        cond['edge_invalid_all'] = self.edge_invalid_all[idx]
        cond['i_zind'] = i_zind
        cond['fsid'] = fsid
        cond['is_row_gt'] = is_row_gt

        set_layout_conditions(cond, rooms, arr, self.n_max_vertex)

        if remove_redundant_rooms:
            arr, arr_new = remove_rooms_by_id(arr, arr_new, cond, id_rooms_unused, rooms)

        arr = np.transpose(arr, [1, 0])
        arr_new = np.transpose(arr_new, [1, 0])
        return arr.astype(float), arr_new.astype(float), cond


def find_panos_inside(vertices, pano_poses, pano_info):
    """Return the source index, pose and metadata of each panorama inside a polygon."""
    poly = Polygon(vertices)
    points = [Point(xy[0], xy[1]) for xy in pano_poses]
    return [(i, pano_poses[i], pano_info[i]) for i, point in enumerate(points) if poly.contains(point)]
