"""
Various utilities for neural networks.
"""

import math

import torch


def update_ema(target_params, source_params, rate=0.99):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.

    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


def mean_flat_no_squeeze(tensor, padding_mask):
    """
    Take the mean over all non-batch dimensions.
    padding_mask: 50 x 2 x 120
    out: 50
    """
    tensor = tensor * padding_mask
    tensor = tensor.sum(dim=list(range(1, len(tensor.shape))))/torch.sum(torch.sum(padding_mask, dim=1), dim=1)
    return tensor


def manh_xy_mapping(x, kwargs, is_syn=False, learn_sigma=False):
    prefix = 'syn_' if is_syn else ''

    n_repeat = int(learn_sigma) + 1
    is_new_xy = kwargs[f'{prefix}is_new_xy'].repeat(1, 1, n_repeat)
    isample_xy = kwargs[f'{prefix}isample_xy'].repeat(1, 1, n_repeat)
    
    if 'vecs_prev' not in kwargs:
        i_needs_samples = torch.where((1 - is_new_xy.int()) * (1 - torch.isnan(isample_xy).int()))
        i_row_from = isample_xy[i_needs_samples].int()
        x[i_needs_samples] = x[(i_needs_samples[0], i_row_from, i_needs_samples[2])]
        return x
    
    i_needs_y_recomp = torch.where(torch.sum((1 - torch.isnan(kwargs['vecs_prev']).int()), 2) == 6)
    i_needs_xy_recomp = torch.where(torch.sum((1 - torch.isnan(kwargs['vecs_prev']).int()), 2) == 4)
    i_needs_samples = torch.where((1 - is_new_xy.int()) * (1 - torch.isnan(isample_xy).int()) * (1 - (torch.sum((1 - torch.isnan(kwargs['vecs_prev']).int()), 2) == 6).int())[:, :, None].repeat(1, 1, 2))
    i_row_from = isample_xy[i_needs_samples].int()
    x[i_needs_samples] = x[(i_needs_samples[0], i_row_from, i_needs_samples[2])]

    wall_vecs = kwargs['vecs_prev'][i_needs_y_recomp][:, :2]
    isample = kwargs['vecs_prev'][i_needs_y_recomp][:, 2].int()
    ixy = kwargs['vecs_prev'][i_needs_y_recomp][:, 3].int()
    xy_prev = x[(i_needs_y_recomp[0], isample)]
    xy_current = x[i_needs_y_recomp]
    xy_delta = xy_current - xy_prev
    xy_delta[(torch.arange(len(ixy)), ixy)] = 0
    vec_delta = (torch.sum(xy_delta, 1) / wall_vecs[(torch.arange(len(ixy)), 1-ixy)])[:, None].repeat(1, 2) * wall_vecs
    x[i_needs_y_recomp[0], i_needs_y_recomp[1], 1-ixy] = x[i_needs_y_recomp[0], isample, 1-ixy] + vec_delta[torch.arange(len(ixy)), 1-ixy].to(torch.float32)
    
    unique_vals = torch.unique(kwargs['vecs_prev'][i_needs_y_recomp][:, 4].int() + i_needs_y_recomp[0] * 1e4)
    cumsum = torch.zeros_like(vec_delta[torch.arange(len(ixy)), ixy].to(torch.float32))
    for val in unique_vals:
        idx_unique = torch.where((kwargs['vecs_prev'][i_needs_y_recomp][:, 4].int() + i_needs_y_recomp[0] * 1e4) == val)[0]
        i_batchs = i_needs_y_recomp[0][idx_unique]
        i_rows = i_needs_y_recomp[1][idx_unique]
        i_rows_distance = i_rows - kwargs['vecs_prev'][i_batchs, i_rows, 4]
        i_rows_distance = torch.where(i_rows_distance > 0, i_rows_distance, i_rows_distance - torch.min(i_rows_distance) + 1 + torch.max(i_rows_distance))
        sorted_idistance = torch.argsort(i_rows_distance)
        idx_row = torch.index_select(idx_unique, 0, sorted_idistance)

        arr = vec_delta[idx_row, ixy[idx_row]].to(torch.float32)
        cumsum[idx_row] = torch.cumsum(arr, 0)

    x[i_needs_y_recomp[0], i_needs_y_recomp[1], ixy] = x[i_needs_y_recomp[0], kwargs['vecs_prev'][i_needs_y_recomp][:, 4].int(), ixy] + cumsum

    # Compute loop-closure point.
    i_prev = kwargs['vecs_prev'][i_needs_xy_recomp[0], i_needs_xy_recomp[1], 2].int()
    i_next = kwargs['vecs_prev'][i_needs_xy_recomp[0], i_needs_xy_recomp[1], 5].int()
    xy_prev = x[i_needs_xy_recomp[0], i_prev, :]
    xy_next = x[i_needs_xy_recomp[0], i_next, :]
    vec_prevnext = xy_next - xy_prev
    vec_prev_norm = torch.nn.functional.normalize(kwargs['vecs_prev'][i_needs_xy_recomp[0], i_needs_xy_recomp[1], :2], 2, 1).to(torch.float32)
    delta = torch.sum(vec_prev_norm * vec_prevnext, 1)[:, None].repeat(1, 2) * vec_prev_norm
    x[i_needs_xy_recomp[0], i_needs_xy_recomp[1], :] = xy_prev + delta

    return x


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
