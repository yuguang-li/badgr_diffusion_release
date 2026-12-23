"""Encode observations grouped by panorama and wall for the two BADGR variants."""

import torch
import torch.nn as nn
from einops import rearrange

from .fourier_features import FourierFeatures


def compute_mean_std_from_pts_with_vecs(xys, mask, normal_vec_flat):
    """Summarize the center and spread along the normal for each observation bin."""
    n_vals = torch.sum(mask, 1)
    n_vals_n0 = torch.where(n_vals == 0, 1, n_vals)
    mean_xys = torch.sum(xys, 1) / n_vals_n0

    shifted_pts = (xys - mean_xys[:, None, :]) * mask
    proj_normal = torch.sum(shifted_pts * normal_vec_flat[:, None, :], 2)
    std_normal = torch.sqrt(torch.sum(proj_normal ** 2, 1)[:, None] / n_vals_n0)

    return mean_xys, std_normal, n_vals


class PanoramaEncoder(nn.Module):
    """Pool 100 wall observations into one embedding per panorama."""

    def __init__(self, channels, variant):
        super().__init__()
        hidden = 512 if variant == "manh" else 1024
        self.conv1 = nn.Conv1d(channels, hidden, 5, stride=5)
        self.conv2 = nn.Conv1d(hidden, hidden, 5, stride=5)
        self.activation = nn.Identity() if variant == "manh" else nn.LeakyReLU(0.1)
        self.v_mlp = nn.Conv1d(hidden, channels, 4)

    def forward(self, obs):
        features = rearrange(obs, 'b p v d -> (b p) d v')
        features = self.activation(self.conv2(self.conv1(features)))
        return rearrange(self.v_mlp(features), '(b p) d k -> b p (d k)', b=obs.shape[0])


class RoomEncoder(nn.Module):
    """Pool panorama observations into one embedding per wall."""

    def __init__(self, channels, n_pano, variant):
        super().__init__()
        if variant == "manh":
            self.conv0 = nn.Identity()
            self.conv1 = nn.Conv1d(channels, 512, 3, stride=3)
            self.activation = nn.Identity()
            self.v_mlp = nn.Conv1d(512, channels, 5)
        else:
            kernel = n_pano // 15
            self.conv0 = nn.Conv1d(channels, 1024, kernel, stride=kernel)
            self.conv1 = nn.Conv1d(1024, 1024, 5, stride=5)
            self.activation = nn.LeakyReLU(0.1)
            self.v_mlp = nn.Conv1d(1024, channels, 3)

    def forward(self, obs):
        features = rearrange(obs, 'b p v d -> (b v) d p')
        features = self.activation(self.conv1(self.conv0(features)))
        return rearrange(self.v_mlp(features), '(b v) d k -> b v (d k)', b=obs.shape[0])


class ObservationBinEncoder(nn.Module):
    """Combine wall statistics and BA updates for the Atlanta variant."""

    def __init__(self, coords_encoder, dim):
        super().__init__()
        self._coords_encoder = coords_encoder
        self._number_encoder = FourierFeatures(1, dim / 4, train=True)
        self._variance_encoder = FourierFeatures(1, dim / 4, train=True)
        self._mask_encoder = nn.Linear(1, int(dim * 2 + dim / 2))
        self.combiner = nn.Linear(int(dim * 3 + dim / 2 + 1), dim)

    def forward(self, xys_sparse, deltas_wall_sparse, deltas_panos_sparse, deltas_valid_sparse, isem_onehot, is_row_valid, wall_params):
        n_batch, n_pano_max, _, _, _ = xys_sparse.shape
        pts_flat = rearrange(xys_sparse, 'b c w n d -> (b c n) w d')
        mask_flat = rearrange(isem_onehot * is_row_valid[:, :, :, None, None], 'b c w n d -> (b c n) w d')
        wall_degs_flat = rearrange(
            wall_params[:, None, :, :1].to(torch.float32).repeat(1, n_pano_max, 1, 1), 'b c n d -> (b c n) d')
        normal_rads_flat = torch.deg2rad(wall_degs_flat - 90)
        normal_vec_flat = torch.cat((torch.sin(normal_rads_flat), torch.cos(normal_rads_flat)), 1)
        mean_flat, scalars_flat, n_pts_flat = compute_mean_std_from_pts_with_vecs(pts_flat, mask_flat, normal_vec_flat)
        mean = rearrange(mean_flat, '(b c n) d -> b c n d', b=n_batch, c=n_pano_max)
        scalars = rearrange(scalars_flat, '(b c n) d -> b c n d', b=n_batch, c=n_pano_max)
        n_pts = rearrange(n_pts_flat, '(b c n) d -> b c n d', b=n_batch, c=n_pano_max)
        normal_vec = rearrange(normal_vec_flat, '(b c n) d -> b c n d', b=n_batch, c=n_pano_max)

        deltas_flat = rearrange(deltas_wall_sparse, 'b c w n -> (b c n) w')
        deltas_mask_flat = rearrange(deltas_valid_sparse, 'b c w n -> (b c n) w')

        n_vals_delta = torch.sum(deltas_mask_flat, 1)
        n_vals_delta_n0 = torch.where(n_vals_delta == 0, 1, n_vals_delta)
        mean_deltas_flat = torch.sum(deltas_flat, 1) / n_vals_delta_n0
        mean_deltas = rearrange(mean_deltas_flat[:, None], '(b c n) d -> b c n d', b=n_batch, c=n_pano_max)
        mean_deltas_xy = mean_deltas.repeat(1, 1, 1, 2) * normal_vec

        deltas_pano_flat = rearrange(deltas_panos_sparse, 'b c w n d -> (b c n) w d')
        mean_deltas_pano_flat = torch.sum(deltas_pano_flat, 1) / n_vals_delta_n0[:, None].repeat(1, 2)
        mean_deltas_pano = rearrange(mean_deltas_pano_flat, '(b c n) d -> b c n d', b=n_batch, c=n_pano_max)

        mean_emb = self._coords_encoder(mean.to(torch.float32))
        delta_xy_emb = self._coords_encoder(mean_deltas_xy.to(torch.float32))
        delta_pano_xy_emb = self._coords_encoder(mean_deltas_pano.to(torch.float32))
        scalars_emb = self._variance_encoder(scalars.to(torch.float32))
        n_pts_emb = self._number_encoder(n_pts.float())
        mask_emb = (n_pts > 0).float()

        emb_combined = torch.cat((mean_emb, scalars_emb, n_pts_emb, delta_xy_emb, delta_pano_xy_emb, mask_emb), -1)
        return self.combiner(emb_combined)


def compute_obs_bin_loss(layers, obs_bins, mean_xys_local_sparse, delta_xys, isem_onehot):
    weight = torch.sum(isem_onehot[:, :, :, :, None], dim=2)
    weight = (weight > 0).float()
    obs_bins_flat = rearrange(obs_bins, 'b c n d -> (b c n) d')
    mean_xys_local_sparse_flat = rearrange(mean_xys_local_sparse, 'b c n d -> (b c n) d')
    obs_bins_pred_flat = layers(obs_bins_flat)
    obs_losses_flat = obs_bins_pred_flat[:, :2] - mean_xys_local_sparse_flat
    obs_losses = rearrange(obs_losses_flat, '(b c n) d -> b c n d', b=obs_bins.shape[0], c=obs_bins.shape[1])

    delta_pred = rearrange(obs_bins_pred_flat[:, 2:], '(b c n) d -> b c n d', b=obs_bins.shape[0], c=obs_bins.shape[1])
    delta_target = delta_xys[:, None, :, :].repeat(1, delta_pred.shape[1], 1, 1)
    delta_losses = delta_pred - (torch.sigmoid(delta_target * 25 * 4) - 0.5)
    delta_losses = delta_losses * weight.repeat(1, 1, 1, 2)

    obs_losses = torch.sum(torch.abs(obs_losses), -1) * weight[:, :, :, 0]
    delta_losses = torch.sum(torch.abs(delta_losses), -1)
    return obs_losses, delta_losses
