import torch

from badgr.geometry.panorama import xy_to_v_tensor
from badgr.geometry.transforms import global_xys_to_local_tensor, to_range


def generate_ray_params_from_pano_poses(poses_tensor, u_val):
    """
    :param poses_tensor: w x 4
    :return: w x 2
    """
    line_start_tensor = poses_tensor[:, :2]
    pano_rads = torch.arctan2(poses_tensor[:, 2], poses_tensor[:, 3])
    ray_rads = u_val * torch.pi * 2.0
    ray_rads_global = ray_rads + pano_rads
    ray_degs_global = to_range(torch.rad2deg(ray_rads_global), [0, 360])
    bias = torch.cos(ray_rads_global) * line_start_tensor[:, 0] - torch.sin(ray_rads_global) * line_start_tensor[:, 1]
    return torch.cat((ray_degs_global[:, None], bias[:, None]), 1)


def intersect_ray_with_line(wall_params, ray_params, poses_tensor, z_cam):
    """
    TODO: Reduce computation by changing mask_keep to b x n x 2048, output b x n x 2048 x 2. Reduce the line intersection using mask_keep.
    :param wall_params: bcw x 2
    :param ray_params: Global ray bcw x 2
    :param poses_tensor: bcw x 4
    :param z_cam: bcw x 1
    :return: bcw x 2
    """
    rads_line_all = torch.deg2rad(wall_params[:, :1])
    k_line_all = torch.cat((torch.cos(rads_line_all), -torch.sin(rads_line_all)), 1)[:, None, :]
    p_line_all = wall_params[:, 1:]
    rads_ray_all = torch.deg2rad(ray_params[:, :1])
    k_ray_all = torch.cat((torch.cos(rads_ray_all), -torch.sin(rads_ray_all)), 1)[:, None, :]
    p_ray_all = ray_params[:, 1:]
    k_all = torch.cat((k_line_all, k_ray_all), 1)
    p_all = torch.cat((p_line_all, p_ray_all), 1)[:, :, None]

    k_all_t = torch.transpose(k_all, 1, 2)
    inverse = torch.inverse(torch.bmm(k_all_t, k_all))

    xys_inters = torch.bmm(torch.bmm(inverse, k_all_t), p_all)
    xys_inters = torch.squeeze(xys_inters, 2)
    vec_inters = xys_inters - poses_tensor[:1, :2]

    xys_inters_local_merged = global_xys_to_local_tensor(xys_inters[None, None, :, :], poses_tensor[None, None, :, :])[0, 0]
    vs_inters_local_merged = xy_to_v_tensor(xys_inters_local_merged, z_cam)

    vec_ray = torch.cat((torch.sin(rads_ray_all), torch.cos(rads_ray_all)), 1)
    similarity = torch.nn.CosineSimilarity(dim=1, eps=1e-6)(vec_ray, vec_inters)
    return torch.where(similarity > 0, vs_inters_local_merged, 2.0 - vs_inters_local_merged)


def reproject_single(pano_xys, wall_biases, pano_rot_vectors, wall_angles, z_cam, u_val, img_size_tensor):
    pano_pose = torch.cat((pano_xys[None, :], pano_rot_vectors[None, :]), 1)
    ray_params = generate_ray_params_from_pano_poses(pano_pose, u_val)
    wall_params = torch.cat((wall_angles[None, :], wall_biases[None, :]), 1)

    vs_inters = intersect_ray_with_line(wall_params, ray_params, pano_pose, z_cam=z_cam[None, :])
    return vs_inters[:, 0] * (img_size_tensor[0] - 1.0)


def projection_inputs(wall_biases, n_batch, n_pano, img_size):
    """Prepare one wall bias, horizontal coordinate and image size per panorama column."""
    biases = wall_biases.sum(1, keepdim=True)
    columns = torch.arange(img_size[1], device=img_size.device) / img_size[1]
    return biases, columns.repeat(n_batch * n_pano)[:, None], img_size.expand(len(biases), -1)


def compute_reproject(wall_biases, wall_angles, pano_xys, pano_rot_vecs, z_cam, n_batch, n_pano, img_size):
    biases, columns, sizes = projection_inputs(wall_biases, n_batch, n_pano, img_size)
    return torch.vmap(reproject_single)(pano_xys, biases, pano_rot_vecs, wall_angles, z_cam, columns, sizes)


def reprojection_error(rows, observed, use_og_error=False):
    """Apply the pseudo-Huber penalty unless raw absolute pixel errors were requested."""
    error = torch.abs(rows - observed)
    return error if use_og_error else (error ** 2.0 + 1.0) ** 0.5 - 1.0


def reproject_errors_single(pano_xys, wall_biases, pano_rot_vectors, wall_angles, z_cam, depth_1d_obs, u_val, img_size_tensor):
    """Differentiable residual for a single column of the bundle adjustment Jacobian."""
    row = reproject_single(pano_xys, wall_biases, pano_rot_vectors, wall_angles, z_cam, u_val, img_size_tensor)
    return reprojection_error(row, depth_1d_obs)


def compute_reproject_error(wall_biases, wall_angles, pano_xys, pano_rot_vecs, z_cam, depth_1d_obs, n_batch, n_pano,
                            img_size, use_og_error=False):
    rows = compute_reproject(wall_biases, wall_angles, pano_xys, pano_rot_vecs, z_cam, n_batch, n_pano, img_size)
    return reprojection_error(rows, depth_1d_obs.reshape_as(rows), use_og_error)
