"""Estimate camera poses and wall offsets from pairwise CoVisPose predictions."""
import itertools
import random

import networkx
import numpy as np
import tqdm
from shapely.geometry import Point, Polygon

from badgr.geometry.primitives import Point2D, Pose
from badgr.geometry.transforms import (
    global_pose_to_local,
    global_xy_to_local,
    local_xy_to_global,
    reverse_relative_pose,
    to_range,
)


def initialize_poses_and_walls_from_covisibility(panoids_picked, orders_picked, poses, covis_data, scale, floor_scale, wall_params, n_walls, vps=None):
    """Estimate camera poses and use them to update observed wall offsets."""
    floor_covis = covis_data['floor_covis']

    poses_new, is_gt = cluster_pairwise_covis_to_global(panoids_picked, orders_picked, poses, floor_covis, scale, floor_scale, vps=vps)

    wall_params_new, wall_updated = update_wall_params(panoids_picked, poses_new, wall_params, covis_data, scale, n_walls, poses)

    return poses_new, is_gt, wall_params_new, wall_updated


def _pano_order(name):
    return int(name.split('.jpg')[0].split('pano_')[-1])


def _filter_covis_pairs(predictions, orders, poses, scale, floor_scale):
    """Select directed pairs using the same reference frame and thresholds for both graph stages."""
    by_order = {}
    for order, pose in zip(orders, poses):
        xy = Point2D(float(-pose.position.x) * scale, float(-pose.position.y) * scale)
        by_order[order] = Pose(xy, pose.rotation)

    references = {}
    pairs = []
    for first, targets in predictions.items():
        source = by_order.get(_pano_order(first))
        if source is None:
            continue
        for second, prediction in targets.items():
            target = by_order.get(_pano_order(second))
            if target is None:
                continue
            relative = global_pose_to_local(target, source)
            xy = prediction['translation'] * 0.404 * floor_scale
            distance = np.linalg.norm(np.asarray(relative.position) - xy)
            if floor_scale == 1.0:
                distance *= 3.5
            rotation = to_range(relative.rotation - prediction['rotation'], [-180, 180])
            if distance < 1.0 and abs(rotation) < 15 and prediction['covis_score'] > 0.1:
                references[first] = source
                references[second] = target
                pairs.append((first, second, prediction['covis_score']))
    return references, pairs


def sample_largest_room_graph(panos, covis_preds_orig, scale, floor_scale, pano_groups, n_sample_proom, roomids_picked=None, orders_picked_input=None):
    """Choose a connected camera set from pairs filtered against the reference poses."""
    order_to_panoid = {}
    panoid_to_pose = {}
    panoid_to_height = {}
    panoids = []
    orders = []
    poses = []
    for panos_room in panos:
        for pano in panos_room:
            if roomids_picked is not None and pano_groups[pano[2][0]][0] not in roomids_picked:
                continue
            order_to_panoid[pano[2][0]] = pano[2][1]
            panoid_to_pose[pano[2][1]] = Pose(Point2D(float(pano[1][0]), float(pano[1][1])), pano[1][3])
            panoid_to_height[pano[2][1]] = pano[1][2]
            orders.append(pano[2][0])
            panoids.append(pano[2][1])
            poses.append(panoid_to_pose[pano[2][1]])

    if len(orders) == 1:
        height_picked = [panoid_to_height[panoid] for panoid in panoids]
        return orders, panoids, poses, height_picked

    _, pairs = _filter_covis_pairs(covis_preds_orig, orders, poses, scale, floor_scale)
    good_pairs = [(_pano_order(first), _pano_order(second)) for first, second, _ in pairs]

    groups_all = {}
    for key, val in pano_groups.items():
        if roomids_picked is not None and val[0] not in roomids_picked:
            continue
        if val not in groups_all:
            groups_all[val] = []
        groups_all[val].append(key)

    if n_sample_proom < 1:
        room_divisions = {}
        for i_room, i_part in groups_all:
            if roomids_picked is not None and i_room not in roomids_picked:
                continue
            if i_room not in room_divisions:
                room_divisions[i_room] = []
            room_divisions[i_room].append(i_part)
        for i_room, i_parts in room_divisions.items():
            if len(i_parts) == 1:
                continue
            does_keep = [random.random() < n_sample_proom for i_part in range(len(i_parts))]
            if np.sum(does_keep) == 0:
                room_divisions[i_room] = [i_parts[random.randint(0, len(i_parts)-1)]]
            else:
                room_divisions[i_room] = [i_part for keep, i_part in zip(does_keep, i_parts) if keep]
        valid_iparts = []
        for key, vals in room_divisions.items():
            for val in vals:
                valid_iparts.append((key, val))
        groups_all = {key: vals for key, vals in groups_all.items() if key in valid_iparts}

    n_sample_proom_new = n_sample_proom if n_sample_proom >= 1 else 1
    for key, vals in groups_all.items():
        if len(vals) < n_sample_proom_new:
            groups_all[key] = [[(val, i) for i, val in enumerate(vals)]]
        else:
            groups_all[key] = [*itertools.combinations(vals, n_sample_proom_new)]
            groups_all[key] = [[(val, i) for i, val in enumerate(this_group)] for this_group in groups_all[key]]
            n_sample = 5
            if len(groups_all) > 20:
                n_sample = 3
            if len(groups_all[key]) > n_sample:
                groups_all[key] = random.sample(groups_all[key], n_sample)

    options = [*itertools.islice(itertools.product(*groups_all.values()),1000000)]
    if len(options) > 100000:
        options_selected = random.sample(options, 100000)
    else:
        options_selected = options

    random.shuffle(options_selected)

    max_n_per_cc = [0, None]
    for option in tqdm.tqdm(options_selected):
        option_vals = [[it[0] for it in item] for item in option]
        option_orders = [[it[1] for it in item] for item in option]
        option_vals = list(itertools.chain.from_iterable(option_vals))
        option_orders = list(itertools.chain.from_iterable(option_orders))
        option_orders = {key: val for key, val in zip(option_vals, option_orders)}
        g = networkx.Graph()
        for order1, order2 in good_pairs:
            if order1 in option_orders and order2 in option_orders:
                g.add_edge((order1, option_orders[order1]), (order2, option_orders[order2]))
        ccs = [*networkx.connected_components(g)]
        if len(ccs) == 0:
            continue
        n_per_cc = [len(cc) for cc in ccs]
        largest_cc = [*ccs[np.argmax(n_per_cc)]]
        largest_cc.sort(key=lambda item: item[1])
        largest_cc = [it[0] for it in largest_cc]
        if max(n_per_cc) > max_n_per_cc[0]:
            max_n_per_cc = [max(n_per_cc), [[*largest_cc]]]
        elif max(n_per_cc) == max_n_per_cc[0]:
            max_n_per_cc[1].append([*largest_cc])

        if max_n_per_cc[0] == len(option) and len(max_n_per_cc[1]) > 100:
            break

    if max_n_per_cc[1] is None:
        return [], [], [], []
    orders_picked = max_n_per_cc[1][random.randint(0, len(max_n_per_cc[1])-1)]

    orders_picked = orders_picked_input if orders_picked_input is not None else orders_picked

    panoids_picked = [order_to_panoid[order] for order in orders_picked]
    poses_picked = [panoid_to_pose[panoid] for panoid in panoids_picked]
    height_picked = [panoid_to_height[panoid] for panoid in panoids_picked]
    return orders_picked, panoids_picked, poses_picked, height_picked


def move_unupdated_walls(wall_updated, wall_params_new, model_kwargs, wall_params, n_wall, scale, rooms, graphs=None, remove_unoccupied=False, poses_old=[]):
    """Propagate measured shifts to unobserved walls and identify unsupported rooms and doors."""
    is_wall_gt = np.ones(n_wall)
    id_rooms = np.unique(np.where(model_kwargs['room_indices'][:n_wall])[1])
    roomid_to_type = {room['idx'] + 1: room['type_str'] for room in rooms}
    id_rooms_unused = [id for id in id_rooms if roomid_to_type[id] not in ['Interior Door', 'Front Door', 'Window', 'Opening']]
    id_doors = [id for id in id_rooms if roomid_to_type[id] in ['Front Door', 'Window', 'Opening']]
    id_windows = [id for id in id_rooms if roomid_to_type[id] == 'Window']
    id_door_objs = [id for id in id_rooms if roomid_to_type[id] in ['Interior Door', 'Front Door', 'Opening']]
    id_doors_interior = [id for id in id_rooms if roomid_to_type[id] == 'Interior Door']
    poses_pt = []
    id_rooms_remove_unoccupied = []
    if remove_unoccupied:
        poses_pt = [Point(pose.position.x, pose.position.y) for pose in poses_old]
    for id_room in id_rooms:
        i_rows = np.where(np.where(model_kwargs['room_indices'][:n_wall])[1] == id_room)[0]
        wall_updated_room_updated = [wall_updated[i_row] for i_row in i_rows if wall_updated[i_row] is not False]
        i_row_updating = [i_row for i_row in i_rows if wall_updated[i_row] is False]

        if remove_unoccupied:
            poly = Polygon(rooms[id_room-1]['vertices'].numpy())
            if np.sum([poly.contains(pt) for pt in poses_pt]) == 0 and id_room not in id_doors + id_doors_interior:
                id_rooms_remove_unoccupied.append(id_room)

        for i_row in i_rows:
            if i_row not in i_row_updating:
                is_wall_gt[i_row] = False

        if not wall_updated_room_updated:
            continue
        pose_shift = np.mean(wall_updated_room_updated, axis=0)
        if id_room in id_rooms_unused:
            id_rooms_unused.remove(id_room)
        for i_row in i_row_updating:
            bias_before = wall_params[0, i_row, 1]
            radian = np.radians(wall_params[0, i_row, 0])
            delta = np.cos(radian + np.pi) * pose_shift[0] - np.sin(radian + np.pi) * pose_shift[1]
            bias_update = (bias_before * scale + delta) / scale
            wall_params_new[0, i_row, 1] = bias_update

    new_edges = [[e1, e2] for [e1, e2] in graphs if e1 + 1 in id_doors or e2 + 1 in id_doors]
    new_edges = [[e1, e2] for [e1, e2] in new_edges if e1 + 1 not in id_rooms_unused and e2 + 1 not in id_rooms_unused]
    new_edges_interior = [[e1, e2] for [e1, e2] in graphs if e1 + 1 in id_doors_interior or e2 + 1 in id_doors_interior]
    new_edges_interior = [[e1, e2] for [e1, e2] in new_edges_interior if e1 + 1 not in id_rooms_unused and e2 + 1 not in id_rooms_unused]
    door_to_edges = {key - 1: [] for key in id_doors_interior}
    for e1, e2 in new_edges_interior:
        e = e1 if e1 + 1 in id_doors_interior else e2
        door_to_edges[e].append([e1, e2])
    graph = networkx.Graph()
    for e in id_doors + id_doors_interior:
        graph.add_node(e)
    for e1, e2 in new_edges:
        graph.add_edge(e1 + 1, e2 + 1)
    for key, edges in door_to_edges.items():
        if len(edges) > 1:
            for edge in edges:
                graph.add_edge(edge[0] + 1, edge[1] + 1)

    id_doors_unused = [e for e in graph.nodes() if len([*networkx.neighbors(graph, e)]) == 0]
    id_rooms_remove_unoccupied = [id for id in id_rooms_remove_unoccupied if id not in id_doors_unused]
    id_doors_unused += id_rooms_remove_unoccupied
    return wall_params_new, is_wall_gt, id_rooms_unused + id_doors_unused, id_windows, id_door_objs


def cluster_pairwise_covis_to_global(panoids, orders, poses, covis_preds_orig, scale, floor_scale, vps=None):
    """Filter pairwise predictions against reference poses and flag cameras that need a fallback."""
    order_to_panoid = dict(zip(orders, panoids))
    poses_gt, pairs = _filter_covis_pairs(covis_preds_orig, orders, poses, scale, floor_scale)
    pairs.sort(key=lambda pair: pair[2], reverse=True)
    global_poses = cluster_covis_poses(
        covis_preds_orig, poses_gt, pairs, order_to_panoid, floor_scale, correct_vp=True, vps=vps
    )

    poses_final = []
    is_gt = []
    for i, panoid in enumerate(panoids):
        if panoid in global_poses:
            poses_final.append(
                Pose(Point2D(-global_poses[panoid].position.x / scale, -global_poses[panoid].position.y / scale),
                     global_poses[panoid].rotation)
            )
            is_gt.append(False)
        else:
            poses_final.append(poses[i])
            is_gt.append(True)
    return poses_final, is_gt


def cluster_covis_poses(covis_preds_orig, poses_gt, pairs, order_to_panoid, floor_scale, correct_vp=False, vps=None):
    """Merge camera groups by composing pairwise poses in descending score order."""
    global_poses = {}
    groups = []
    pano_group = {}

    for panoid1, panoid2, _ in pairs:
        if panoid1 in pano_group and pano_group[panoid1] == pano_group.get(panoid2):
            continue
        order1 = _pano_order(panoid1)
        order2 = _pano_order(panoid2)
        panoid1_og = order_to_panoid[order1]
        panoid2_og = order_to_panoid[order2]

        if panoid1_og not in global_poses and panoid2_og not in global_poses:
            anchor = poses_gt[panoid1]
            if order1 in (37, 38):
                anchor = Pose(Point2D(anchor.position.x + 0.15, anchor.position.y - 0.2), anchor.rotation)
            global_poses[panoid1_og] = anchor
            groups.append([panoid1])
            if pano_group:
                pano_group[panoid1] = max([pano_group[panoid_temp] for panoid_temp in pano_group]) + 1
            else:
                pano_group[panoid1] = 0

        predictions = covis_preds_orig[panoid1][panoid2]

        relative_pose = Pose(
            Point2D(predictions["translation"][0][0] * 0.404 * floor_scale,
                    predictions["translation"][0][1] * 0.404 * floor_scale),
            predictions["rotation"]
        )

        if correct_vp:
            pose1_gt = poses_gt[panoid1]
            pose2_gt = poses_gt[panoid2]

            vp1 = to_range(pose1_gt.rotation, [0, 90])
            vp2 = to_range(pose2_gt.rotation, [0, 90])
            if vps and panoid1 in vps:
                vp1 = to_range(-vps[panoid1], [0, 90])
            if vps and panoid2 in vps:
                vp2 = to_range(-vps[panoid2], [0, 90])

            angle_snap_to_90 = compute_target_rotation_that_aligns_directions(
                vp1,
                vp2,
                0,
                relative_pose.rotation,
            )
            angle_snap_to_45 = (
                    compute_target_rotation_that_aligns_directions(
                        vp1,
                        vp2,
                        0,
                        relative_pose.rotation + 45,
                    )
                    - 45
            )
            delta_snap_to_90 = to_range(angle_snap_to_90 - relative_pose.rotation, (-180, 180))
            delta_snap_to_45 = to_range(angle_snap_to_45 - relative_pose.rotation, (-180, 180))
            if abs(delta_snap_to_90) < abs(delta_snap_to_45) and abs(delta_snap_to_90) < 10:
                relative_pose.rotation = angle_snap_to_90
            elif abs(delta_snap_to_90) > abs(delta_snap_to_45) and abs(delta_snap_to_45) < 10:
                relative_pose.rotation = angle_snap_to_45

        if panoid1_og in global_poses and panoid2_og in global_poses:
            if pano_group[panoid1] != pano_group[panoid2]:
                first_group = pano_group[panoid1]
                second_group = pano_group[panoid2]
                pose1_global = global_poses[panoid1_og]
                pose2_global = global_poses[panoid2_og]

                xy = local_xy_to_global(relative_pose.position, pose1_global)
                rotation = pose1_global.rotation + relative_pose.rotation
                pose2_global_new = Pose(xy, rotation=rotation)
                new_global_poses = {}
                new_global_poses[panoid2] = pose2_global_new
                for panoid in groups[second_group]:
                    if panoid == panoid2:
                        continue
                    order = _pano_order(panoid)
                    panoid_og = order_to_panoid[order]
                    xy = global_xy_to_local(global_poses[panoid_og].position, pose2_global)
                    rotation = global_poses[panoid_og].rotation - pose2_global.rotation
                    xy = local_xy_to_global(xy, pose2_global_new)
                    rotation = pose2_global_new.rotation + rotation
                    new_global_poses[panoid] = Pose(xy, rotation=rotation)
                groups[first_group] += groups[second_group]
                del groups[second_group]
                for panoid, pose in new_global_poses.items():
                    order = _pano_order(panoid)
                    panoid_og = order_to_panoid[order]
                    global_poses[panoid_og] = pose
                    pano_group[panoid] = first_group
                for panoid in pano_group:
                    if pano_group[panoid] >= second_group:
                        pano_group[panoid] -= 1
        elif panoid1_og not in global_poses and panoid2_og in global_poses:
            pose2 = global_poses[panoid2_og]
            group_id = pano_group[panoid2]
            relative_pose = reverse_relative_pose(relative_pose)
            xy = local_xy_to_global(relative_pose.position, pose2)
            rotation = pose2.rotation + relative_pose.rotation
            global_poses[panoid1_og] = Pose(xy, rotation=rotation)
            groups[group_id].append(panoid1)
            pano_group[panoid1] = group_id
        else:
            group_id = pano_group[panoid1]
            pose1 = global_poses[panoid1_og]
            xy = local_xy_to_global(relative_pose.position, pose1)
            rotation = pose1.rotation + relative_pose.rotation
            pose2 = Pose(xy, rotation=rotation)
            global_poses[panoid2_og] = pose2
            groups[group_id].append(panoid2)
            pano_group[panoid2] = group_id

    return global_poses


def update_wall_params(panoids, poses, wall_params, covis_data, scale, n_walls, poses_old):
    """Average wall offsets and pose shifts weighted by the number of contributing columns."""
    all_wall_updates = {}

    for i_pano, panoid in enumerate(panoids):
        pose = poses[i_pano]
        xy_global = [-pose.position.x * scale, -pose.position.y * scale]
        xy_old = [-poses_old[i_pano].position.x * scale, -poses_old[i_pano].position.y * scale]

        if panoid not in covis_data['local_walls']:
            continue

        for edge, edge_new in zip(covis_data['local_walls'][panoid]['wall_updates'], covis_data['local_walls'][panoid]['wall_updates_new']):
            id_lookup = edge[1].split('-')
            id_lookup = f'{id_lookup[0]}-{id_lookup[1]}-{int(int(id_lookup[2]) / 100)}'
            # Outdoor rooms are not included.
            if id_lookup not in covis_data['edge_lookups']:
                continue
            i_wall = covis_data['edge_lookups'][id_lookup][2]
            radian = edge_new['radian']
            pose_pred = edge_new['pose_pred']
            bias_update = -(edge[-1] + np.cos(radian + np.pi) * (xy_global[0] + pose_pred[0]) - np.sin(radian + np.pi) * (xy_global[1] + pose_pred[1]))
            delta_pose = np.array([xy_global[0] - xy_old[0], xy_global[1] - xy_old[1]])

            all_wall_updates.setdefault(i_wall, []).append((bias_update, edge_new['n_cols'], delta_pose))

    wall_params_new = wall_params.clone()
    wall_updated = [False] * n_walls
    for wall_index, updates in all_wall_updates.items():
        weighted_offsets = [offset * weight for offset, weight, _ in updates]
        weighted_shifts = [shift * weight for _, weight, shift in updates]
        total_weight = np.sum([weight for _, weight, _ in updates])
        wall_params_new[0, wall_index, 1] = np.sum(weighted_offsets) / total_weight / scale
        wall_updated[wall_index] = np.sum(np.array(weighted_shifts), 0) / total_weight
    return wall_params_new, wall_updated


def compute_pano_rotation_offset_by_aligning_directions(
    align_degs_ref: float, align_degs_tar: float, rotation_degs_ref: float
) -> float:
    """Return the rotation offset in degrees that aligns the two directions."""
    return -(align_degs_tar - align_degs_ref - rotation_degs_ref)


def compute_target_rotation_that_aligns_directions(
    align_degs_ref: float, align_degs_tar: float, rotation_degs_ref: float, rotation_degs_tar: float
) -> float:
    """Choose the aligned angle within a quarter turn centered on the target rotation."""
    offset_deg = compute_pano_rotation_offset_by_aligning_directions(align_degs_ref, align_degs_tar, rotation_degs_ref)
    return to_range(-offset_deg, (rotation_degs_tar - 45, rotation_degs_tar + 45))
