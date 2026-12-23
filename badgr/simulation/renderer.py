"""Render panorama observations for synthetic training layouts."""

import torch

from badgr.simulation.projection import render_panorama_boundaries
from badgr.simulation.wall_noise import perturb_walls_per_view


class CudaRendererWithNoise:
    """Render clean and optionally perturbed floor boundaries in minibatches."""

    def __init__(self, noise_ratio=0.1, noise_mean=0.0, noise_std=0.032, depth_thresh=4.0, n_line_sample=3000, n_mini_batch_size=8):
        self.noise_ratio = noise_ratio
        self.noise_mean = noise_mean
        self.noise_std = noise_std
        self.depth_thresh = depth_thresh
        self.n_line_sample = n_line_sample
        self.n_mini_batch_size = n_mini_batch_size

    def render_noisy_batch(self, cond):
        """Render clean and noisy observations from the same training microbatch."""
        num_segments = int(cond['n_non_window'].max())
        lines = cond['lines'][:, :, :num_segments] * 5.0
        poses = cond['poses_global'] * 5.0
        heights = cond['z_cam'] * 5.0
        wall_ids = cond['ilines'][:, :, :num_segments]
        valid_walls = cond['is_line_invalid_map'][:, :, :num_segments]

        def render(segments):
            row_batches, index_batches = [], []
            for start in range(0, len(segments), self.n_mini_batch_size):
                batch = slice(start, start + self.n_mini_batch_size)
                rows, indices = render_panorama_boundaries(
                    segments[batch], poses[batch], heights[batch],
                    rotate_180=True, n_line_sample=self.n_line_sample,
                )
                row_batches.append(rows)
                index_batches.append(indices)
            segment_indices = torch.cat(index_batches)
            mapped = torch.gather(wall_ids, 2, segment_indices)
            padding = mapped == -1
            mapped = torch.where(padding, 0, mapped)
            valid = torch.gather(valid_walls, 2, mapped)
            return torch.cat(row_batches), mapped, torch.where(padding, 0, valid), segment_indices

        clean_rows, clean_ids, clean_valid, segment_indices = render(lines)
        noisy_rows, noisy_ids, noisy_valid = clean_rows, clean_ids, clean_valid
        new_lines = movement_info = None
        if self.noise_ratio > 0:
            new_lines, movement_info = perturb_walls_per_view(
                lines, wall_ids, cond['wall_groups'], cond['line_junctions'][:, :num_segments].long(),
                clean_rows, segment_indices, poses, cond['n_panos'],
                noise_ratio=self.noise_ratio, noise_mean=self.noise_mean,
                noise_std=self.noise_std, depth_thresh=self.depth_thresh,
            )
            noisy_rows, noisy_ids, noisy_valid, _ = render(new_lines)

        return {
            'rs_clean': clean_rows,
            'ilines_clean': clean_ids,
            'row_valid_clean': clean_valid,
            'rs_noisy': noisy_rows,
            'ilines_noisy': noisy_ids,
            'row_valid_noisy': noisy_valid,
            'new_lines': new_lines,
            'movement_indo': movement_info,  # Preserve the original output key.
        }
