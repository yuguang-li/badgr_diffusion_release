"""Convert between floor coordinates and equirectangular panorama observations."""

import torch

from badgr.geometry.transforms import local_xys_to_global_tensor


def xy_to_u_tensor(xys_tensor: torch.Tensor) -> torch.Tensor:
    """Project local floor points to normalized horizontal panorama coordinates."""
    return (torch.arctan2(xys_tensor[..., 0], xys_tensor[..., 1]) / torch.pi + 1.0) / 2.0


def xy_to_v_tensor(xys_tensor: torch.Tensor, height: float) -> torch.Tensor:
    """Project local floor points to normalized vertical panorama coordinates."""
    depth = torch.norm(xys_tensor, dim=-1, keepdim=True)
    return 1.0 - torch.arctan(depth / height) / torch.pi


def xy_to_uv_tensor(xys_tensor: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
    """Project local floor points to normalized panorama coordinates."""
    u = xy_to_u_tensor(xys_tensor)
    return torch.cat((u.unsqueeze(-1), xy_to_v_tensor(xys_tensor, height)), dim=-1)


def uvs_to_xys(uvs_arr: torch.Tensor, height: float) -> torch.Tensor:
    """Intersect normalized panorama rays with the floor at the given camera height."""
    theta = uvs_arr[..., 1] * torch.pi
    phi = uvs_arr[..., 0] * torch.pi * 2.0
    x = torch.sin(theta) * torch.sin(phi)
    y = torch.sin(theta) * torch.cos(phi)
    scale = height / torch.cos(theta)
    return torch.stack((x * scale, y * scale), dim=-1)


def _boundary_to_local(rows, height):
    """Convert floor boundary pixels into one local XY point per panorama column."""
    width = rows.shape[-1]
    u = torch.arange(width, device=rows.device) / width
    uv = torch.stack((u.expand_as(rows), rows / (width / 2)), dim=-1)
    return uvs_to_xys(uv, height)


def v_to_depths(vs, height):
    """Convert vertical pixel coordinates into horizontal distances from the camera."""
    return torch.norm(_boundary_to_local(vs, height), dim=-1)


def depth_to_global_xys(depths, poses_tensor, height):
    """Back-project floor boundary rows into global XY positions for every panorama column."""
    local = _boundary_to_local(depths, height)
    return local_xys_to_global_tensor(local, poses_tensor[:, :, None, :])
