import torch
from einops import rearrange

from badgr.planar_ba.optim_utils import sigmoid, sparsify_pano_xy_wall_biases


def post_delta_step(n_batch, n_pano, n_wall, img_size_tensor, is_row_valid, row_duplicated_info, isem_layer_1d_tensor, delta, step):
    delta = delta * is_row_valid.tensor.repeat(1, delta.shape[1])

    delta_pano_row = delta[:, None, :2]
    delta_wall_row = delta[:, None, 2:]
    delta_pano_row, delta_wall_row = sparsify_pano_xy_wall_biases(
        delta_pano_row, delta_wall_row, isem_layer_1d_tensor.tensor.to(torch.int64),
        n_pano, n_batch, n_wall, img_size_tensor)
    delta_wide = torch.cat((delta_pano_row, delta_wall_row), 1)

    delta_by_batch = rearrange(delta_wide, '(b cw) d -> b cw d', b=n_batch)

    delta_by_batch_walls = delta_by_batch[:, :, (n_pano * 2):]
    new_delta_walls = average_delta_wall(delta_by_batch_walls, step)

    delta_by_batch_poses = delta_by_batch[:, :, :(n_pano * 2)]
    new_delta_poses = average_delta_pose(delta_by_batch_poses, step, n_pano)

    new_delta = torch.cat((new_delta_poses, new_delta_walls), 2)
    new_delta = rearrange(new_delta, 'b cw d -> (b cw) d')

    row_copied = torch.where(row_duplicated_info.tensor == -1, 1, 0).repeat(1, new_delta.shape[1])
    row_copied = torch.sum(new_delta * row_copied, 0)[None, :].repeat(new_delta.shape[0], 1)
    new_delta = torch.where(row_duplicated_info.tensor.repeat(1, new_delta.shape[1]) == 1, row_copied, new_delta)

    new_delta_x = torch.sum(new_delta[:, :n_pano], 1)[:, None]
    new_delta_y = torch.sum(new_delta[:, n_pano:(n_pano * 2)], 1)[:, None]
    new_delta_wall = torch.sum(new_delta[:, (n_pano * 2):], 1)[:, None]
    new_delta_compact = torch.cat((new_delta_x, new_delta_y, new_delta_wall), 1)

    return new_delta_compact


def average_delta_wall(delta, step):
    new_delta, delta_positions = average_delta(delta)
    return new_delta[:, None, :].repeat(1, delta.shape[1], 1) * delta_positions


def average_delta_pose(delta, step, n_pano):
    new_delta, _ = average_delta(delta)
    new_delta = new_delta[:, None, :].repeat(1, delta.shape[1], 1)
    img_width = int(delta.shape[1] / n_pano)

    mask = torch.nn.functional.one_hot(torch.arange(n_pano, device=delta.device)).repeat(1, 2)
    mask = torch.repeat_interleave(mask, img_width, dim=0)[None, :, :]
    mask[:, :512, :] = 0
    mask[:, :, [0, n_pano]] = 0
    new_delta = new_delta * mask
    return new_delta


def average_delta(delta):
    delta_positions = (delta != 0).int()
    delta = sigmoid(delta, 0.25, 0.4)

    total_weights = torch.sum(delta_positions, 1)
    total_weights = torch.where(total_weights == 0, 1.0, total_weights)
    total_deltas = torch.sum(delta, 1)

    total_deltas_pos = torch.norm(torch.where(delta > 0, delta, 0), 1, dim=1)
    total_deltas_neg = -torch.norm(torch.where(delta < 0, delta, 0), 1, dim=1)

    total_weights_pos = torch.sum(torch.where(delta > 0, 1, 0), 1)
    total_weights_pos = torch.where(total_weights_pos == 0, 1, total_weights_pos)
    total_weights_neg = torch.sum(torch.where(delta < 0, 1, 0), 1)
    total_weights_neg = torch.where(total_weights_neg == 0, 1, total_weights_neg)
    delta_average_pos = total_deltas_pos / total_weights_pos
    delta_average_neg = total_deltas_neg / total_weights_neg

    total_deltas_abs = torch.sum(torch.where(delta > 0, delta, 0), 1) + torch.sum(torch.where(delta < 0, -delta, 0), 1)

    voted_deltas = (total_deltas_pos < total_deltas_abs * 0.6).int() * (
            total_deltas_pos > total_deltas_abs * 0.4).int() * (total_deltas_abs > 0).int()

    voted_total_deltas = torch.where(
        voted_deltas > 0,
        torch.where(torch.abs(delta_average_neg) > delta_average_pos, total_deltas_neg, total_deltas_pos),
        total_deltas
    )
    voted_total_weights = torch.where(
        voted_deltas > 0,
        torch.where(torch.abs(delta_average_neg) > delta_average_pos, total_weights_neg, total_weights_pos),
        total_weights
    )

    new_delta = voted_total_deltas / voted_total_weights
    return new_delta, delta_positions
