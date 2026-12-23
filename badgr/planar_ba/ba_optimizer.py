from functools import partial
from typing import List, Optional, Tuple

import theseus
import torch

from badgr.planar_ba.post_columns_proc import post_delta_step
from badgr.planar_ba.reprojection import (
    compute_reproject,
    projection_inputs,
    reprojection_error,
    reproject_errors_single,
)


class WallReprojection(theseus.CostFunction):
    def __init__(
            self,
            n_batch: int,
            n_pano: int,
            n_wall: int,
            img_size: torch.Tensor,
            device: Optional[str] = 'cpu',
            wall_angles=None,
            wall_biases=None,
            pano_xys=None,
            pano_rot_vecs=None,
            z_cam=None,
            depth_1d_obs=None,
            isem_layer_1d=None,
            is_row_valid_all=None,
            row_duplicated_info=None,
            weight=None,
            name=None,
            vis_debug=False
    ):
        if weight is None:
            weight = theseus.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=torch.float64))
        super().__init__(
            cost_weight=weight,
            name=name,
        )
        self.n_batch = n_batch
        self.n_pano = n_pano
        self.n_wall = n_wall
        self.img_size = img_size
        self.device = device
        self._vis_debug = vis_debug
        n_batch_bundled = n_batch * n_pano * img_size[1].int()

        self.wall_angles = theseus.Variable(
            torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="wall_angles"
        ) if wall_angles is None else wall_angles

        self.wall_biases = theseus.Vector(
            tensor=torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="wall_biases"
        ) if wall_biases is None else wall_biases

        self.pano_xys = theseus.Vector(
            tensor=torch.ones((n_batch_bundled, 2), dtype=torch.float64, device=device), name="pano_xys"
        ) if pano_xys is None else pano_xys

        self.pano_rot_vecs = theseus.Variable(
            torch.ones((n_batch_bundled, 2), dtype=torch.float64, device=device), name="pano_rot_vecs"
        ) if pano_rot_vecs is None else pano_rot_vecs

        self.z_cam = theseus.Variable(
            torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="z_cam"
        ) if z_cam is None else z_cam

        self.depth_1d_obs = theseus.Variable(
            torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="depth_1d_obs"
        ) if depth_1d_obs is None else depth_1d_obs

        self.isem_layer_1d = theseus.Variable(
            torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="isem_layer_1d"
        ) if isem_layer_1d is None else isem_layer_1d

        self.is_row_valid_all = theseus.Variable(
            torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="is_row_valid_all"
        ) if is_row_valid_all is None else is_row_valid_all

        self.row_duplicated_info = theseus.Variable(
            torch.ones((n_batch_bundled, 1), dtype=torch.float64, device=device), name="row_duplicated_info"
        ) if row_duplicated_info is None else row_duplicated_info

        self.register_optim_vars(["pano_xys", "wall_biases"])
        self.register_aux_vars(
            ["wall_angles", "pano_rot_vecs", "z_cam", "depth_1d_obs", "isem_layer_1d", "is_row_valid_all", "row_duplicated_info"]
        )

    def error(self) -> torch.Tensor:
        rows = compute_reproject(
            self.wall_biases.tensor, self.wall_angles.tensor, self.pano_xys.tensor, self.pano_rot_vecs.tensor,
            self.z_cam.tensor, self.n_batch, self.n_pano, self.img_size,
        )
        error = reprojection_error(rows, self.depth_1d_obs.tensor)
        if self._vis_debug:
            from badgr.visualization.optimization import draw_iteration

            valid_errors = (error * self.is_row_valid_all.tensor).reshape(self.n_batch, -1)
            print(valid_errors.sum(1).detach().cpu().numpy())
            draw_iteration(rows, self.depth_1d_obs.tensor, self.n_batch, self.n_pano, self.img_size)
        return error

    def jacobians(self) -> Tuple[List[torch.Tensor], torch.Tensor]:
        biases, columns, sizes = projection_inputs(self.wall_biases.tensor, self.n_batch, self.n_pano, self.img_size)
        jacobian = torch.func.jacrev(reproject_errors_single, argnums=(0, 1))
        panos, walls = torch.vmap(jacobian)(
            self.pano_xys.tensor, biases, self.pano_rot_vecs.tensor, self.wall_angles.tensor,
            self.z_cam.tensor, self.depth_1d_obs.tensor, columns, sizes,
        )
        panos = torch.where(torch.abs(panos) < 1e-2, 0, panos)
        return [panos, walls], self.error()

    def dim(self) -> int:
        return 1

    def _copy_impl(self, new_name: Optional[str] = None) -> "WallReprojection":
        return WallReprojection(
            self.n_batch,
            self.n_pano,
            self.n_wall,
            self.img_size,
            device=self.device,
            wall_angles=self.wall_angles.copy(),
            wall_biases=self.wall_biases.copy(),
            pano_xys=self.pano_xys.copy(),
            pano_rot_vecs=self.pano_rot_vecs.copy(),
            z_cam=self.z_cam.copy(),
            depth_1d_obs=self.depth_1d_obs.copy(),
            isem_layer_1d=self.isem_layer_1d.copy(),
            is_row_valid_all=self.is_row_valid_all.copy(),
            row_duplicated_info=self.row_duplicated_info.copy(),
            weight=self.weight.copy(),
            name=self.name if new_name is None else new_name,
            vis_debug=self._vis_debug,
        )


def get_ba_layer(n_max_vertex, n_pano, img_size_tensor, device=torch.device('cpu'), vis_debug=False, max_iteration=None, step_size=None, n_mini_batch=8):
    img_size = img_size_tensor.to(torch.float64)

    objective = theseus.Objective(dtype=torch.float64).to(device=device)
    weight = theseus.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=torch.float64))
    cost_function = WallReprojection(
        n_mini_batch, n_pano, n_max_vertex, img_size, weight=weight, name='wall_projection', device=device, vis_debug=vis_debug
    )
    objective.add(cost_function)

    post_delta_func = partial(
        post_delta_step, n_mini_batch, n_pano, n_max_vertex, img_size_tensor,
        cost_function.is_row_valid_all, cost_function.row_duplicated_info,
        cost_function.isem_layer_1d
    )
    if device == torch.device('cpu'):
        lm = theseus.LevenbergMarquardt(
            objective,
            theseus.CholeskyDenseSolver,
            vectorize=True,
            max_iterations=max_iteration or 60,
            step_size=step_size or 0.8,
            adaptive_damping=True,
            post_delta_fn=post_delta_func
        )
    else:
        lm = theseus.LevenbergMarquardt(
            objective,
            theseus.LUCudaSparseSolver,
            vectorize=False,
            max_iterations=max_iteration or 50,
            step_size=step_size or 0.8,
            adaptive_damping=True,
            post_delta_fn=post_delta_func
        )
    theseus_layer = theseus.TheseusLayer(lm, vectorize=False)
    theseus_layer.to(device)
    return theseus_layer
