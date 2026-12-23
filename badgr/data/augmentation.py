"""Rotate layouts and simulate wall dropout and boundary noise during training."""

import torch
from einops import rearrange


def rotate_layout_in_place(arr, rotation):
    """Rotate a point, a list of points or segment endpoints by 0 to 3 quarter turns."""
    if arr.ndim == 1:
        if rotation == 1:
            arr[[0, 1]] = arr[[1, 0]]
            arr[0] = -arr[0]
        elif rotation == 2:
            arr[[0, 1]] = -arr[[0, 1]]
        elif rotation == 3:
            arr[[0, 1]] = arr[[1, 0]]
            arr[1] = -arr[1]
    elif arr.shape[1] == 2:
        if rotation == 1:
            arr[:, [0, 1]] = arr[:, [1, 0]]
            arr[:, 0] = -arr[:, 0]
        elif rotation == 2:
            arr[:, [0, 1]] = -arr[:, [0, 1]]
        elif rotation == 3:
            arr[:, [0, 1]] = arr[:, [1, 0]]
            arr[:, 1] = -arr[:, 1]
    elif arr.shape[1] == 4:
        if rotation == 1:
            arr[:, [0, 1, 2, 3]] = arr[:, [1, 0, 3, 2]]
            arr[:, [0, 2]] = -arr[:, [0, 2]]
        elif rotation == 2:
            arr[:, [0, 1, 2, 3]] = -arr[:, [0, 1, 2, 3]]
        elif rotation == 3:
            arr[:, [0, 1, 2, 3]] = arr[:, [1, 0, 3, 2]]
            arr[:, [1, 3]] = -arr[:, [1, 3]]
    else:
        raise Exception('Unexpected array shape in function rotate_layout_in_place()')


def drop_out_by_isem(depth_1d_obs, isem_layer_1d, is_row_valid_all, drop_out_mask, noise_config, add_r_noise=False):
    """Mask dropped walls and optionally perturb their boundary rows.

    Observations have shape (batch, camera, column). The dropout mask uses
    a wall index in its last dimension so all columns on a wall share noise.
    """
    n_max_vertex = 300

    n_batch = isem_layer_1d.shape[0]
    n_pano_max = isem_layer_1d.shape[1]
    img_width = isem_layer_1d.shape[2]

    isem_layer_1d_flat = rearrange(isem_layer_1d, 'b c w -> (b c w)')
    isem_layer_1d_flat_one_hot = torch.nn.functional.one_hot(isem_layer_1d_flat, n_max_vertex)
    isem_layer_1d_one_hot = rearrange(isem_layer_1d_flat_one_hot, '(b c w) d -> b c w d', b=n_batch, c=n_pano_max, w=img_width)

    drop_out_mask_sparse = drop_out_mask[:, :, None, :].repeat(1, 1, img_width, 1)
    drop_out_mask_sparse = drop_out_mask_sparse * isem_layer_1d_one_hot

    is_row_valid_all_sparse = is_row_valid_all[:, :, :, None].repeat(1, 1, 1, n_max_vertex)
    is_row_valid_all_sparse = torch.where(isem_layer_1d_one_hot == 1, is_row_valid_all_sparse, 0)
    is_row_valid_all_sparse = is_row_valid_all_sparse * (1 - drop_out_mask[:, :, None, :].repeat(1, 1, img_width, 1))
    is_row_valid_all_dropped = torch.sum(is_row_valid_all_sparse, 3)

    max_noise = noise_config['dropout_invalid_wall_noise_max']
    depth_noise_by_wall_pano = torch.rand_like(drop_out_mask, dtype=torch.float32) * max_noise * 2 - max_noise
    if not add_r_noise:
        depth_noise_by_wall_pano *= 0
    depth_noise_by_wall_pano = depth_noise_by_wall_pano[:, :, None, :].repeat(1, 1, img_width,
                                                                              1) * isem_layer_1d_one_hot
    depth_1d_noised = depth_1d_obs + torch.sum(depth_noise_by_wall_pano, 3)
    depth_1d_noised = torch.clamp(depth_1d_noised, 128, 255)
    depth_1d_dropped = torch.where(torch.sum(drop_out_mask_sparse, 3) == 1, depth_1d_noised, depth_1d_obs)
    return depth_1d_dropped, is_row_valid_all_dropped


def generate_drop_out_mask(isem_layer_1d, noise_config):
    """Sample a dropout decision for each wall based on its visible column count."""
    n_max_vertex = 300
    n_batch, n_pano_max, img_width = isem_layer_1d.shape

    isem_layer_1d_flat = rearrange(isem_layer_1d, 'b c w -> (b c w)')
    isem_layer_1d_flat_one_hot = torch.nn.functional.one_hot(isem_layer_1d_flat, n_max_vertex)
    isem_layer_1d_one_hot = rearrange(isem_layer_1d_flat_one_hot, '(b c w) d -> b c w d', b=n_batch,
                                            c=n_pano_max, w=img_width)

    ncols = torch.sum(isem_layer_1d_one_hot, 2)

    small_wall_size_max = noise_config['dropout_small_size_max']
    small_wall_size_min = noise_config['dropout_small_size_min']
    small_wall_drop_out_rate = noise_config['dropout_small_rate']
    large_wall_drop_out_rate = noise_config['dropout_large_rate']

    small_drop_out_rand = torch.rand_like(ncols, dtype=torch.float32) < small_wall_drop_out_rate
    large_drop_out_rand = torch.rand_like(ncols, dtype=torch.float32) < large_wall_drop_out_rate
    drop_out_mask = torch.where(ncols <= small_wall_size_max, small_drop_out_rand, large_drop_out_rand)
    drop_out_mask = torch.where(ncols <= small_wall_size_min, 1, drop_out_mask)
    return drop_out_mask


def drop_out_on_rendered(per_pano_renders, noise_config):
    """Update rendered boundary rows and validity flags in place."""
    depth_1d_obs_noisy = per_pano_renders['rs_noisy']
    isem_layer_1d_noisy = per_pano_renders['ilines_noisy']
    is_row_valid_all_noisy = per_pano_renders['row_valid_noisy']

    drop_out_mask = generate_drop_out_mask(isem_layer_1d_noisy, noise_config)
    depth_1d_noisy_dropped, is_row_valid_all_noisy_dropped = drop_out_by_isem(
        depth_1d_obs_noisy, isem_layer_1d_noisy, is_row_valid_all_noisy, drop_out_mask, noise_config, add_r_noise=True)

    per_pano_renders['rs_noisy'] = depth_1d_noisy_dropped
    per_pano_renders['row_valid_noisy'] = is_row_valid_all_noisy_dropped
