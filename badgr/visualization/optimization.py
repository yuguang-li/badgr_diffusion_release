"""Draw per-iteration bundle adjustment diagnostics."""

import os

from badgr.utils.paths import env_path
from badgr.visualization.panorama import draw_floors_on_pano_cvpr


def draw_iteration(i_rows, depth_1d_obs, n_batch, n_pano, img_size, vis_folder=None):
    vis_folder = vis_folder or env_path("VIS_DIR")
    img_width = int(img_size[1])
    for i_batch in range(n_batch):
        os.makedirs(os.path.join(vis_folder, str(i_batch)), exist_ok=True)
        for i_pano in range(n_pano):
            img_path = os.path.join(vis_folder, str(i_batch), f'proj_{i_pano}.png')
            i_start = (i_batch * n_pano + i_pano) * img_width
            i_end = i_start + img_width
            draw_floors_on_pano_cvpr(img_path, i_rows[i_start:i_end, 0])
            img_path = os.path.join(vis_folder, str(i_batch), f'gt_{i_pano}.png')
            draw_floors_on_pano_cvpr(img_path, None, cs_gt=depth_1d_obs[i_start:i_end, 0])
