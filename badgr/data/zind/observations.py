"""Read ZInD floor scales, vanishing points and panorama observations."""
import csv
import json
import os
import pickle

import numpy as np
import torch

from badgr.utils.paths import env_path


def extract_scales_from_floor_map(floor_map):
    """Index floor scales by floor ID and room scales by panorama ID."""
    floors = floor_map['floor_shapes']
    floor_scales = {floor_id: floor['scale'] for floor_id, floor in floors.items()}
    pano_to_room_scale = {}
    for floor in floors.values():
        for room_id, room in floor['room_shapes'].items():
            for pano_id in floor_map['room_shapes'][room_id]['panos']:
                pano_to_room_scale[pano_id] = room['scale']
    return {'floor_scales': floor_scales, 'pano_to_room_scale': pano_to_room_scale}


def load_zind_vanishing_points(csv_path):
    """Index predicted vanishing angles by tour and panorama name."""
    angles = {}
    with open(csv_path, newline='') as file:
        for row in csv.DictReader(file):
            angles.setdefault(row['i_tour'], {})[row['pano_name']] = float(row['angle'])
    return angles


def gather_external_inputs(zillow_dir, version_config, panos_proom, edge_lookups, roomids_del, i_zind, guid, fsid, floor_number, idx, use_corner_v2):
    """Cache aligned observations and filter the floor's panorama groups in place."""
    final_dir = env_path("ZIND_CACHE_DIR") / f'{i_zind}_{fsid}'
    covis_dir_corner = version_config.covis_dir
    path_covis_corner = os.path.join(covis_dir_corner, i_zind, 'covis_predictions_corner_v2.pk')
    with open(path_covis_corner, 'rb') as fb:
        data_covis_corner = pickle.load(fb)
    floor_covis_corner = data_covis_corner['floor_%02d' % floor_number]

    if use_corner_v2 or i_zind == '1218':
        floor_covis = floor_covis_corner
    else:
        path_covis = os.path.join(version_config.covis_dir_thru, i_zind, 'covis_predictions_thrudoor.pk')
        with open(path_covis, 'rb') as fb:
            data_covis = pickle.load(fb)
        floor_covis = data_covis['floor_%02d' % floor_number]

    path_door_merged = os.path.join(f'{zillow_dir}/zind_merge_doors', i_zind,
                                    'test_door', f'{guid}_{fsid}_vis_data.pk')
    with open(path_door_merged, 'rb') as fb:
        door_merged_data = pickle.load(fb)

    path_covis_isem = os.path.join(version_config.covis_isem_dir, f'{i_zind}.pk')
    with open(path_covis_isem, 'rb') as fb:
        covis_isem_data = pickle.load(fb)

    pk_path = f'{zillow_dir}/clean/{i_zind}.pk'
    with open(pk_path, 'rb') as fb:
        tour_data_clean = pickle.load(fb)
    floor_data_clean = tour_data_clean['fs'][fsid]

    panoids = []
    pano_orders = []
    for i, room_panos in enumerate(panos_proom[idx]):
        kept = [pano for pano in room_panos if pano[2][1] in door_merged_data]
        panos_proom[idx][i] = kept
        panoids.extend(pano[2][1] for pano in kept)
        pano_orders.extend(pano[2][0] for pano in kept)

    covis_isem_entries = covis_isem_data.get('panos', covis_isem_data)
    iseg_per_pano = torch.zeros((len(panoids), 512, 3), dtype=int)
    vis_boundary_per_pano = torch.zeros((len(panoids), 512), dtype=int)
    for i, panoid in enumerate(panoids):
        labels = []
        if panoid in covis_isem_entries:
            entry = covis_isem_entries[panoid]
            covis_labels_pred = entry['labels'] if 'panos' in covis_isem_data else entry
            for label in covis_labels_pred:
                if label is None:
                    labels.append((-1, -1, -1))
                    continue
                bits = label.split('-')
                if bits[-1].isnumeric():
                    bits[-1] = str(int(int(bits[-1]) / 100))
                new_key = '-'.join(bits)
                if new_key not in edge_lookups[idx]:
                    labels.append((-1, -1, -1))
                    continue
                labels.append(edge_lookups[idx][new_key])
        else:
            for label in door_merged_data[panoid]['labels']:
                bits = label.split('-')
                if bits[-1].isnumeric() and bits[0] == 'w':
                    bits[-1] = str(int(int(bits[-1]) / 100))
                new_key = '-'.join(bits)
                if new_key.startswith('aw'):
                    labels.append((-1, -1, -1))
                elif new_key.startswith('d') and new_key not in edge_lookups[idx]:
                    labels.append((-1, -1, -1))
                elif bits[1] in roomids_del[idx]:
                    labels.append((-1, -1, -1))
                elif new_key in edge_lookups[idx]:
                    labels.append(edge_lookups[idx][new_key])
                else:
                    labels.append((-1, -1, -1))

        iseg_per_pano[i] = torch.tensor(labels)
        vis_boundary_per_pano[i] = (torch.tensor(
            door_merged_data[panoid]['visible_boundary']) / torch.pi + 0.5) * 256 - 0.5

    pred_boundary = [None] * len(panoids)
    keys_used = set()
    for key1 in floor_covis_corner:
        for key2 in floor_covis_corner[key1]:
            entry = floor_covis_corner[key1][key2]
            if key1 not in keys_used:
                order1 = int(key1.split('.')[0].split('_')[-1])
                if order1 not in pano_orders:
                    continue
                i_pano1 = pano_orders.index(order1)
                pred_boundary[i_pano1] = entry['boundary1']
                keys_used.add(key1)
            if key2 not in keys_used:
                order2 = int(key2.split('.')[0].split('_')[-1])
                if order2 not in pano_orders:
                    continue
                i_pano2 = pano_orders.index(order2)
                pred_boundary[i_pano2] = entry['boundary2']
                keys_used.add(key2)
    i_panos_del = np.flatnonzero([item is None for item in pred_boundary])
    if len(i_panos_del):
        if len(i_panos_del) == len(pred_boundary):
            return None, None
        panoids = [panoid for i_pano, panoid in enumerate(panoids) if i_pano not in i_panos_del]
        pano_orders = [order for i_pano, order in enumerate(pano_orders) if i_pano not in i_panos_del]
        for i_proom, this_proom in enumerate(panos_proom[idx]):
            panos_proom[idx][i_proom] = [item for item in this_proom if item[2][1] in panoids]

        pred_boundary = torch.tensor([item for item in pred_boundary if item is not None])[:, 0, :]
        vis_boundary_per_pano = torch.cat(
            [vis_boundary_per_pano[i][None, :] for i in range(vis_boundary_per_pano.shape[0]) if
                i not in i_panos_del], 0)
        iseg_per_pano = torch.cat(
            [iseg_per_pano[i][None, :, :] for i in range(iseg_per_pano.shape[0]) if i not in i_panos_del], 0)
    else:
        new_pred = torch.zeros((0, 1024), dtype=torch.float32)
        for item in pred_boundary:
            new_pred = torch.cat((new_pred, torch.tensor(item)), 0)
        pred_boundary = new_pred

    floor_map_path = os.path.join(version_config.json_dir, f"{guid}.json")
    with open(floor_map_path, "r") as f:
        floor_map = json.load(f)
    scales = extract_scales_from_floor_map(floor_map)

    bundle = {
        'vis_boundary_per_pano': vis_boundary_per_pano,
        'pred_boundary': pred_boundary,
        'iseg_per_pano': iseg_per_pano,
        'covis_isem_data': covis_isem_data,
        'annotation': floor_data_clean,
        'panoids': panoids,
        'pano_orders': pano_orders,
        'scales': scales
    }

    os.makedirs(final_dir, exist_ok=True)
    with open(os.path.join(final_dir, 'processed_annot.pk'), 'wb') as fb:
        pickle.dump(bundle, fb)

    bundle['floor_covis'] = floor_covis
    return bundle, floor_covis
