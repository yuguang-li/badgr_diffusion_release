"""Convert panorama observations to and from planar bundle adjustment tensors."""

from functools import partial

import torch
from einops import rearrange

from badgr.planar_ba.inputs import pad_ba_batch_param, select_wall_rows


def sigmoid(x, stretch, scale):
    """Bound the magnitude of residuals and updates with a centered sigmoid."""
    y = (1.0 / (1.0 + torch.exp(-x / stretch)) - 0.5) * scale * 2.0
    return y


def sparsify_pano_xy_wall_biases(rows_pano_in, rows_wall_in, isem_layer_1d_tensor, n_panos, n_batch, n_wall,
                                 img_size_tensor):
    """Expand per-column XY and bias derivatives into sparse camera and wall blocks."""
    device = img_size_tensor.device
    img_width = img_size_tensor[1].int()
    rows_pano_in = rows_pano_in.squeeze(1)
    rows_wall_in = rows_wall_in.squeeze(1)
    mask_pano = torch.nn.functional.one_hot(torch.arange(n_panos, device=device), num_classes=n_panos)
    mask_pano = mask_pano[None, :, None, :].repeat(n_batch, 1, img_width, 1)
    mask_pano = rearrange(mask_pano, 'b c w d -> (b c w) d', b=n_batch, c=n_panos, w=img_width)
    rows_pano_x = rows_pano_in[:, :1].repeat(1, n_panos) * mask_pano
    rows_pano_y = rows_pano_in[:, 1:].repeat(1, n_panos) * mask_pano
    rows_pano_xy = torch.cat((rows_pano_x[:, :, None], rows_pano_y[:, :, None]), 2)
    rows_pano_xy = rearrange(rows_pano_xy, 'b c d -> b (d c)')

    wall_sampling = rearrange(isem_layer_1d_tensor, 'w d -> (w d)').to(torch.int64)
    wall_sampling_one_hot = torch.nn.functional.one_hot(wall_sampling, num_classes=n_wall)
    rows_wall_bias = rows_wall_in.repeat(1, n_wall) * wall_sampling_one_hot
    return rows_pano_xy, rows_wall_bias


def sparsify_compact_rows_by_pano_walls(rows_in, isem_layer_1d_tensor, n_pano, n_batch, n_wall):
    """Group column values by batch, panorama, wall and image column."""
    wall_sampling = rearrange(isem_layer_1d_tensor, 'w d -> (w d)')
    wall_sampling_one_hot = torch.nn.functional.one_hot(wall_sampling, num_classes=n_wall)
    rows_by_walls = rows_in.repeat(1, n_wall) * wall_sampling_one_hot

    rows_by_pano_wall = rearrange(rows_by_walls, '(b c w) n -> b c n w', b=n_batch, c=n_pano)
    return rows_by_pano_wall


def generate_delta_bins(
        delta_rows, is_row_valid_flat, row_duplicated_info,
        isem_layer_1d_flat, n_batch, n_pano, n_wall, does_sigmoid=True):
    """Group camera and wall updates by observation and fix the first camera's position."""
    if does_sigmoid:
        delta_rows = sigmoid(delta_rows, 0.25, 0.4)

    delta_rows_pano_x = sparsify_compact_rows_by_pano_walls(
        delta_rows[:, :1], isem_layer_1d_flat.to(torch.int64), n_pano, n_batch, n_wall)
    delta_rows_pano_y = sparsify_compact_rows_by_pano_walls(
        delta_rows[:, 1:2], isem_layer_1d_flat.to(torch.int64), n_pano, n_batch, n_wall)
    delta_rows_wall_bias = sparsify_compact_rows_by_pano_walls(
        delta_rows[:, 2:], isem_layer_1d_flat.to(torch.int64), n_pano, n_batch, n_wall)
    rows_valid_compact = is_row_valid_flat * (1 - row_duplicated_info)
    rows_valid_final = sparsify_compact_rows_by_pano_walls(
        rows_valid_compact, isem_layer_1d_flat.to(torch.int64), n_pano, n_batch, n_wall)

    delta_rows_pano_xy = torch.cat((delta_rows_pano_x[:, :, :, :, None], delta_rows_pano_y[:, :, :, :, None]), 4)

    delta_rows_pano_xy[:, 0, :, :, :] = 0

    return delta_rows_pano_xy, delta_rows_wall_bias, rows_valid_final


def extract_wall_biases_from_solution(wall_biases, pano_xys, isem_layer_1d, wall_angles, pano_rot_vec, n_batch,
                                      n_max_vertex, img_width):
    """Average optimized wall parameters over their observed columns and recover camera poses."""
    split_batch = partial(rearrange, pattern='(b cw) d -> b cw d', b=n_batch)
    n_col_per_semantic = torch.sum(
        torch.nn.functional.one_hot(split_batch(isem_layer_1d)[:, :, 0].to(torch.int64), n_max_vertex)
        , 1)
    n_col_per_semantic = torch.where(n_col_per_semantic == 0, 1.0, n_col_per_semantic)
    wall_biases_extracted = (torch.sum(split_batch(wall_biases), 1) / n_col_per_semantic)[:, :, None]

    pano_poses = extract_pano_poses_from_solution(pano_xys, pano_rot_vec, img_width.int(), n_batch)

    wall_angles_sparse = split_batch(wall_angles).repeat(1, 1, n_max_vertex) * torch.nn.functional.one_hot(
        split_batch(isem_layer_1d)[:, :, 0].to(torch.int64), n_max_vertex)
    wall_angles_extracted = (torch.sum(wall_angles_sparse, 1) / n_col_per_semantic)[:, :, None]
    wall_params = torch.cat((wall_angles_extracted, wall_biases_extracted), 2)
    return pano_poses, wall_params


def extract_pano_poses_from_solution(pano_xys, pano_rot_vec, img_width, n_batch):
    """Recover one XY position and rotation vector per panorama from repeated column rows."""
    device = pano_xys.device
    split_batch = partial(rearrange, pattern='(b cw) d -> b cw d', b=n_batch)
    n_pano = pano_xys.shape[0] / img_width / n_batch
    pano_xs, pano_ys = torch.tensor_split(pano_xys, 2, 1)
    pano_xs_compact = torch.sum(split_batch(pano_xs), 2)[:, :, None]
    pano_ys_compact = torch.sum(split_batch(pano_ys), 2)[:, :, None]
    pano_poses = torch.cat((pano_xs_compact, pano_ys_compact, split_batch(pano_rot_vec)), 2)
    pano_poses = pano_poses[:, torch.arange(n_pano.int(), device=device).int() * img_width, :]
    return pano_poses


def prepare_inputs_to_ba_layer(raw_samples_batch, n_max_vertex, n_max_pano, img_size_tensor):
    """Flatten and pad camera, wall and observation tensors for bundle adjustment."""
    device = img_size_tensor.device
    [poses_global_batch, wall_params_batch, z_cam_batch, isem_layer_1d_batch, depth_1d_obs_batch, n_panos, is_row_valid_batch] = raw_samples_batch

    img_width = img_size_tensor[1].int()

    pano_xys_sparse_all = torch.zeros((0, 2 * n_max_pano), dtype=torch.float64).to(device)
    pano_rot_vectors_all = torch.zeros((0, 2), dtype=torch.float64).to(device)
    wall_angles_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    wall_biases_sparse_all = torch.zeros((0, n_max_vertex), dtype=torch.float64).to(device)
    z_cam_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    isem_layer_1d_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    depth_1d_obs_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    is_row_valid_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    row_duplicated_info = torch.zeros((0, 1), dtype=torch.float64).to(device)

    for i_batch, n_pano in enumerate(n_panos):
        wall_params_in_aug_merged = wall_params_batch[i_batch, :, :][None, None, :, :].repeat(1, n_pano, 1, 1)
        wall_params_in_aug_merged = rearrange(wall_params_in_aug_merged, 'b c l d -> (b c) l d')
        isem_layer_1d_in = isem_layer_1d_batch[i_batch, :n_pano, :][None, :, :].to(torch.int64)
        isem_layer_1d_merged = rearrange(isem_layer_1d_in, 'b c d -> (b c) d')

        is_row_valid_merged = is_row_valid_batch[i_batch, :n_pano, :][None, :, :]
        is_row_valid_merged = rearrange(is_row_valid_merged[:, :, :, None], 'b c w d -> (b c w) d')

        wall_params_mapped = select_wall_rows(wall_params_in_aug_merged, isem_layer_1d_merged)
        wall_params_mapped = rearrange(wall_params_mapped, '(b split) w d -> b split w d', split=n_pano)

        poses_global_in = poses_global_batch[i_batch, :n_pano, :][None, :, :]
        pano_poses_mapped = poses_global_in[:, :, None, :].repeat(1, 1, img_width, 1)

        pano_xys_merged = rearrange(pano_poses_mapped[:, :, :, :2], 'b c w d -> (b c w) d')
        pano_rot_vectors_merged = rearrange(pano_poses_mapped[:, :, :, 2:], 'b c w d -> (b c w) d')
        wall_angles_merged = rearrange(wall_params_mapped[:, :, :, :1], 'b c w d -> (b c w) d')
        wall_biases_merged = rearrange(wall_params_mapped[:, :, :, 1:], 'b c w d -> (b c w) d')

        isem_layer_1d_flat = rearrange(isem_layer_1d_in, 'b c w -> (b c w)')
        isem_layer_1d_merged_one_hot = torch.nn.functional.one_hot(isem_layer_1d_flat, n_max_vertex)
        wall_biases_sparse = wall_biases_merged.repeat(1, n_max_vertex) * isem_layer_1d_merged_one_hot

        isem_pano_1d_one_hot = torch.nn.functional.one_hot(torch.arange(n_pano, device=device), num_classes=n_pano)
        isem_pano_1d_one_hot = isem_pano_1d_one_hot[None, :, None, :].repeat(1, 1, img_width, 1)
        isem_pano_1d_one_hot = rearrange(isem_pano_1d_one_hot, 'b c w d -> (b c w) d', b=1, c=n_pano, w=img_width)

        n_pad = n_max_pano - n_pano
        pano_xs_sparse = pano_xys_merged[:, :1] * isem_pano_1d_one_hot
        pano_xs_sparse_padded = torch.cat((pano_xs_sparse, torch.zeros((pano_xs_sparse.shape[0], n_pad), device=device)), 1)
        pano_ys_sparse = pano_xys_merged[:, 1:] * isem_pano_1d_one_hot
        pano_ys_sparse_padded = torch.cat((pano_ys_sparse, torch.zeros((pano_ys_sparse.shape[0], n_pad), device=device)), 1)
        pano_xys_sparse_padded = torch.cat((pano_xs_sparse_padded, pano_ys_sparse_padded), 1)

        z_cam_in = z_cam_batch[i_batch, :][None, :]
        z_cam_final = z_cam_in[:, :, None, :].repeat(1, 1, img_width, 1)
        z_cam_final = rearrange(z_cam_final, 'b c w d -> (b c w) d')

        depth_1d_obs_in = depth_1d_obs_batch[i_batch, :n_pano, :][None, :, :]
        depth_1d_obs_final = rearrange(depth_1d_obs_in[:, :, :, None], 'b c w d -> (b c w) d')
        isem_layer_1d_final = rearrange(isem_layer_1d_merged[:, :, None], 'bc w d -> (bc w) d')

        n_pad = n_max_pano * img_width - wall_angles_merged.shape[0]
        is_row_valid_single = torch.cat((is_row_valid_merged, torch.zeros((n_pad, 1), device=device)), 0)

        row_duplicated_info_single = torch.ones_like(is_row_valid_single)
        row_duplicated_info_single = row_duplicated_info_single.index_fill_(0, torch.arange(n_pano * img_width, device=device), 0)

        pad_func = partial(pad_ba_batch_param, n_max_pano, img_size_tensor)
        pano_xys_sparse_all = torch.cat((pano_xys_sparse_all, pad_func(pano_xys_sparse_padded)), 0)
        pano_rot_vectors_all = torch.cat((pano_rot_vectors_all, pad_func(pano_rot_vectors_merged)), 0)
        wall_angles_all = torch.cat((wall_angles_all, pad_func(wall_angles_merged)), 0)
        wall_biases_sparse_all = torch.cat((wall_biases_sparse_all, pad_func(wall_biases_sparse)), 0)
        z_cam_all = torch.cat((z_cam_all, pad_func(z_cam_final)), 0)
        isem_layer_1d_all = torch.cat((isem_layer_1d_all, pad_func(isem_layer_1d_final)), 0)
        depth_1d_obs_all = torch.cat((depth_1d_obs_all, pad_func(depth_1d_obs_final)), 0)
        is_row_valid_all = torch.cat((is_row_valid_all, is_row_valid_single), 0)
        row_duplicated_info = torch.cat((row_duplicated_info, row_duplicated_info_single), 0)

    n_panos_tensor = n_panos
    params = [
        pano_xys_sparse_all.to(device=device),  # b_c_w x 2c
        pano_rot_vectors_all.to(device=device),  # b_c_w x 2
        wall_angles_all.to(device=device),  # b_c_w x 1
        wall_biases_sparse_all.to(device=device),  # b_c_w x l
        z_cam_all.to(device=device),  # b_c_w x 1
        isem_layer_1d_all.to(device=device),  # b_c_w x 1
        depth_1d_obs_all.to(device=device),  # b_c_w x 1
        is_row_valid_all.to(device=device),  # b_c_w x 1
        row_duplicated_info.to(device=device), # b_c_w x 1
        n_panos_tensor.to(device=device) # b
    ]
    return params


def prepare_poses_to_ba_layer(raw_samples_batch, n_max_pano, img_size_tensor):
    """Flatten camera poses and observations for bundle adjustment with fixed walls."""
    device = img_size_tensor.device
    [poses_global_batch, z_cam_batch, isem_layer_1d_batch, depth_1d_obs_batch, n_panos, is_row_valid_batch] = raw_samples_batch

    img_width = img_size_tensor[1].int()

    pano_xys_sparse_all = torch.zeros((0, 2 * n_max_pano), dtype=torch.float64).to(device)
    pano_rot_vectors_all = torch.zeros((0, 2), dtype=torch.float64).to(device)
    z_cam_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    isem_layer_1d_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    depth_1d_obs_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    is_row_valid_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    row_duplicated_info = torch.zeros((0, 1), dtype=torch.float64).to(device)

    for i_batch, n_pano in enumerate(n_panos):
        isem_layer_1d_in = isem_layer_1d_batch[i_batch, :n_pano, :][None, :, :].to(torch.int64)
        isem_layer_1d_merged = rearrange(isem_layer_1d_in, 'b c d -> (b c) d')

        is_row_valid_merged = is_row_valid_batch[i_batch, :n_pano, :][None, :, :]
        is_row_valid_merged = rearrange(is_row_valid_merged[:, :, :, None], 'b c w d -> (b c w) d')

        poses_global_in = poses_global_batch[i_batch, :n_pano, :][None, :, :]
        pano_poses_mapped = poses_global_in[:, :, None, :].repeat(1, 1, img_width, 1)

        pano_xys_merged = rearrange(pano_poses_mapped[:, :, :, :2], 'b c w d -> (b c w) d')
        pano_rot_vectors_merged = rearrange(pano_poses_mapped[:, :, :, 2:], 'b c w d -> (b c w) d')

        isem_pano_1d_one_hot = torch.nn.functional.one_hot(torch.arange(n_pano, device=device), num_classes=n_pano)
        isem_pano_1d_one_hot = isem_pano_1d_one_hot[None, :, None, :].repeat(1, 1, img_width, 1)
        isem_pano_1d_one_hot = rearrange(isem_pano_1d_one_hot, 'b c w d -> (b c w) d', b=1, c=n_pano, w=img_width)

        n_pad = n_max_pano - n_pano
        pano_xs_sparse = pano_xys_merged[:, :1] * isem_pano_1d_one_hot
        pano_xs_sparse_padded = torch.cat(
            (pano_xs_sparse, torch.zeros((pano_xs_sparse.shape[0], n_pad), device=device)), 1)
        pano_ys_sparse = pano_xys_merged[:, 1:] * isem_pano_1d_one_hot
        pano_ys_sparse_padded = torch.cat(
            (pano_ys_sparse, torch.zeros((pano_ys_sparse.shape[0], n_pad), device=device)), 1)
        pano_xys_sparse_padded = torch.cat((pano_xs_sparse_padded, pano_ys_sparse_padded), 1)

        z_cam_in = z_cam_batch[i_batch, :][None, :]
        z_cam_final = z_cam_in[:, :n_pano, None, :].repeat(1, 1, img_width, 1)
        z_cam_final = rearrange(z_cam_final, 'b c w d -> (b c w) d')

        depth_1d_obs_in = depth_1d_obs_batch[i_batch, :n_pano, :][None, :, :]
        depth_1d_obs_final = rearrange(depth_1d_obs_in[:, :, :, None], 'b c w d -> (b c w) d')
        isem_layer_1d_final = rearrange(isem_layer_1d_merged[:, :, None], 'bc w d -> (bc w) d')

        n_pad = n_max_pano * img_width - is_row_valid_merged.shape[0]
        is_row_valid_single = torch.cat((is_row_valid_merged, torch.zeros((n_pad, 1), device=device)), 0)

        row_duplicated_info_single = torch.ones_like(is_row_valid_single)
        row_duplicated_info_single = row_duplicated_info_single.index_fill_(0, torch.arange(n_pano * img_width,
                                                                                            device=device), 0)

        pad_func = partial(pad_ba_batch_param, n_max_pano, img_size_tensor)
        pano_xys_sparse_all = torch.cat((pano_xys_sparse_all, pad_func(pano_xys_sparse_padded)), 0)
        pano_rot_vectors_all = torch.cat((pano_rot_vectors_all, pad_func(pano_rot_vectors_merged)), 0)
        z_cam_all = torch.cat((z_cam_all, pad_func(z_cam_final)), 0)
        isem_layer_1d_all = torch.cat((isem_layer_1d_all, pad_func(isem_layer_1d_final)), 0)
        depth_1d_obs_all = torch.cat((depth_1d_obs_all, pad_func(depth_1d_obs_final)), 0)
        is_row_valid_all = torch.cat((is_row_valid_all, is_row_valid_single), 0)
        row_duplicated_info = torch.cat((row_duplicated_info, row_duplicated_info_single), 0)

    n_panos_tensor = n_panos
    params = [
        pano_xys_sparse_all.to(device=device),  # b_c_w x 2c
        pano_rot_vectors_all.to(device=device),  # b_c_w x 2
        z_cam_all.to(device=device),  # b_c_w x 1
        isem_layer_1d_all.to(device=device),  # b_c_w x 1
        depth_1d_obs_all.to(device=device),  # b_c_w x 1
        is_row_valid_all.to(device=device),  # b_c_w x 1
        row_duplicated_info.to(device=device),  # b_c_w x 1
        n_panos_tensor.to(device=device)  # b
    ]
    return params
