"""Assemble padded camera and wall tensors for planar bundle adjustment."""

from functools import partial

import torch
from einops import rearrange

from badgr.geometry.walls import generate_wall_params_from_xys_connections


def shrink_sparse_tensor(input, mask, len_truncated):
    """Compact valid rows in each batch, truncating or zero-padding to the requested length."""
    batch_size, num_rows, num_features = input.shape
    device = input.device
    indices = torch.arange(num_rows, device=device, dtype=torch.int64)[None, :].repeat(batch_size, 1)
    indices = torch.where(mask, indices, 1e6)
    row_indices = indices.sort(1).values.to(torch.int64)

    row_indices = row_indices[:, :len_truncated, None].repeat(1, 1, num_features)
    padding = row_indices == 1e6
    row_indices = torch.where(padding, 0, row_indices)
    output = torch.where(padding, 0, torch.gather(input, 1, row_indices))
    return output


def pad_ba_batch_param(n_max_pano, img_size_tensor, param):
    """Repeat the final observation to fill the remaining panorama columns."""
    img_width = img_size_tensor[1].int()
    n_row_padded = n_max_pano * img_width - param.shape[0]
    row_copied = param[-1:, :]
    param_padded = torch.cat((param, row_copied.repeat(n_row_padded, 1)), 0)
    return param_padded


def pad_ba_raw_param(param, n_max):
    """Repeat the first row of a camera parameter array up to the requested capacity."""
    n_padded = n_max - param.shape[0]
    rows_copied = param[:1]
    new_param = torch.cat((param, rows_copied.repeat(n_padded, 1)), 0)
    return new_param


def _camera_batch(samples, key, capacity):
    """Stack independently padded camera parameters for all layouts."""
    return torch.stack([pad_ba_raw_param(sample[key][0].double(), capacity) for sample in samples])


def _wall_batch(samples, key, capacity):
    return torch.cat([sample[key][:, :capacity] for sample in samples]).double()


def generate_raw_sample_batch_noised(raw_samples, n_pano_max, n_vertex_max):
    """Batch simulated camera poses, wall parameters, heights and panorama counts."""
    return [
        _camera_batch(raw_samples, 'poses_tensor_noised', n_pano_max),
        _wall_batch(raw_samples, 'wall_params_noised', n_vertex_max),
        _camera_batch(raw_samples, 'z_cam', n_pano_max),
        [sample['poses_tensor_noised'].shape[1] for sample in raw_samples],
    ]


def generate_raw_sample_batch(raw_samples, n_pano_max, n_vertex_max):
    """Batch reference and predicted geometry with camera heights, counts and reference flags."""
    return [
        _camera_batch(raw_samples, 'poses_tensor', n_pano_max),
        _wall_batch(raw_samples, 'wall_params', n_vertex_max),
        _camera_batch(raw_samples, 'z_cam', n_pano_max),
        [sample['poses_tensor'].shape[1] for sample in raw_samples],
        _camera_batch(raw_samples, 'poses_tensor_noised', n_pano_max),
        _wall_batch(raw_samples, 'wall_params_noised', n_vertex_max),
        torch.stack([torch.as_tensor(sample['is_row_gt']) for sample in raw_samples]).unsqueeze(-1),
    ]


def select_wall_rows(wall_params, wall_ids):
    """Gather wall parameters for each panorama using its column-to-wall indices."""
    return torch.vmap(torch.index_select, in_dims=(0, None, 0))(wall_params, 0, wall_ids)


def generate_wall_params_flat(
    sample, model_kwargs, isem_layer_1d, n_vertex_max, n_max_pano, img_size_tensor, n_panos, wall_degrees=None
):
    """Map wall angles and sparse biases to flattened camera observation columns."""
    device = sample.device
    sample = sample.permute([0, 2, 1])
    connections = model_kwargs['connections'].to(int)

    wall_params_batch = generate_wall_params_from_xys_connections(sample, connections, wall_degrees=wall_degrees)

    wall_angles_all = torch.zeros((0, 1), dtype=torch.float64).to(device)
    wall_biases_sparse_all = torch.zeros((0, n_vertex_max), dtype=torch.float64).to(device)

    for i_batch, n_pano in enumerate(n_panos):
        i_row_start = int(i_batch * n_max_pano * img_size_tensor[1])
        wall_params_in_aug_merged = wall_params_batch[i_batch, :, :][None, None, :, :].repeat(1, n_pano, 1, 1)
        wall_params_in_aug_merged = rearrange(wall_params_in_aug_merged, 'b c l d -> (b c) l d')

        isem_layer_1d_batch = isem_layer_1d[i_row_start : int(i_row_start + img_size_tensor[1] * n_pano), 0]
        isem_layer_1d_merged = rearrange(isem_layer_1d_batch, '(bc d) -> bc d', bc=n_pano)

        isem_layer_1d_merged_one_hot = torch.nn.functional.one_hot(isem_layer_1d_batch, n_vertex_max)

        wall_params_mapped = select_wall_rows(wall_params_in_aug_merged, isem_layer_1d_merged)
        wall_params_mapped = rearrange(wall_params_mapped, '(b split) w d -> b split w d', split=n_pano)

        wall_angles_merged = rearrange(wall_params_mapped[:, :, :, :1], 'b c w d -> (b c w) d')
        wall_biases_merged = rearrange(wall_params_mapped[:, :, :, 1:], 'b c w d -> (b c w) d')

        wall_biases_sparse = wall_biases_merged.repeat(1, n_vertex_max) * isem_layer_1d_merged_one_hot

        pad_func = partial(pad_ba_batch_param, n_max_pano, img_size_tensor)
        wall_angles_all = torch.cat((wall_angles_all, pad_func(wall_angles_merged)), 0)
        wall_biases_sparse_all = torch.cat((wall_biases_sparse_all, pad_func(wall_biases_sparse)), 0)

    return wall_angles_all.to(device=device), wall_biases_sparse_all.to(device=device)
