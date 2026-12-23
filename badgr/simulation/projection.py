"""Project floor plan walls into panorama boundary rows and wall indices."""

import torch
from torchinterp1d import interp1d

from badgr.geometry.panorama import xy_to_u_tensor, xy_to_uv_tensor
from badgr.geometry.transforms import global_xys_to_local_tensor, to_range


def render_panorama_boundaries(lines_global, poses, z_global, rotate_180=False, n_line_sample=3000):
    """Return the floor boundary row and visible wall index for each panorama column."""
    # Both endpoints of every wall share the same camera pose and height.
    endpoints = lines_global.unflatten(-1, (2, 2))
    local = global_xys_to_local_tensor(endpoints, poses[:, :, None, None, :])
    if rotate_180:
        local = -local

    starts, ends = local.unbind(dim=-2)
    rows = project_wall_segments_to_boundary_rows(
        starts, ends, z_global[:, :, None, :], (256, 512), n_line_sample=n_line_sample
    )
    return rows.max(dim=-2)


def project_wall_segments_to_boundary_rows(xys1, xys2, z_global_dense, img_size, n_line_sample=3000):
    """Project each wall to image columns and mark hidden or out-of-span rows with -1."""
    height, width = img_size
    u1, u2 = xy_to_u_tensor(xys1), xy_to_u_tensor(xys2)
    cs1 = torch.round(u1 * width - 0.5).int()
    cs2 = torch.round(u2 * width - 0.5).int()
    outside = mask_columns_outside_wall_span(cs1, cs2, img_size)

    delta = xys2 - xys1
    normal = torch.rad2deg(torch.arctan2(delta[..., 0], delta[..., 1])) + 90
    vertex_angles = torch.stack((u1, u2), dim=-1) * 360
    angles = to_range(vertex_angles - normal.unsqueeze(-1), (-180, 180))
    hidden = ~(angles.abs() <= 90).any(dim=-1, keepdim=True)

    # Rotate seam-crossing walls before sampling so each wall has a continuous
    # horizontal coordinate. Undo the half turn on the interpolated rows.
    crosses = (u1 - u2).abs().unsqueeze(-1) > 0.5
    start = torch.where(crosses, -xys1, xys1)
    end = torch.where(crosses, -xys2, xys2)
    uv = xy_to_uv_tensor(linspace(start, end, n_line_sample), z_global_dense.unsqueeze(-2))
    uv = uv.reshape(-1, n_line_sample, 2)
    columns = torch.arange(width, device=xys1.device) / width
    v = interp1d(uv[..., 0], uv[..., 1], columns).reshape(*u1.shape, width)
    v = torch.where(crosses, v.roll(-(v.shape[-1] // 2), dims=-1), v)
    return torch.where(outside | hidden, -1.0, v * height - 0.5)


def mask_columns_outside_wall_span(cs1, cs2, img_size):
    """Mask columns outside the shorter arc, keeping both endpoint columns."""
    width = img_size[1]
    columns = torch.arange(width, device=cs1.device)
    low = torch.minimum(cs1, cs2).unsqueeze(-1)
    high = torch.maximum(cs1, cs2).unsqueeze(-1)
    return torch.where(
        high - low > width / 2,
        (columns > low) & (columns < high),
        (columns < low) | (columns > high),
    )


def linspace(start, end, num):
    """Sample evenly spaced points between each pair of segment endpoints."""
    t = torch.linspace(0, 1, num, device=start.device)
    samples = start.unsqueeze(-1) + (end - start).unsqueeze(-1) * t
    return samples.transpose(-1, -2)
