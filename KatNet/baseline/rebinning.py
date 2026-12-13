from __future__ import annotations

import csv
import logging
from types import SimpleNamespace

import numpy as np
import tqdm
from tqdm import tqdm
import torch
import torch.nn.functional as F
from pathlib import Path
from KatNet.dataset.geometry import build_geometry_dict
from KatNet.dataset.read_img import _resolve_count_img, read_dicom_img
from KatNet.dataset.read_proj import _resolve_count, read_dicom
from KatNet.logging_utils import is_console_logging_enabled
import pdb


logger = logging.getLogger(__name__)
'''
in paper rebin 2001:
This factorization can be viewed as a four-step procedure:
1. Slice selection. Selection of a number of slices through the object. These slices can be
planar or non-planar.
2. Rebinning. Estimation of a complete ZD tomographic dataset (sinogram) for each selected
slice using the measured CB projections.
3. 2D reconstruction. Reconstruction of each selected slice from its estimated sinogram.
4. Axial interpolation. Interpolation of the reconstructed slices to obtain the transaxial slices
to be visualized. This step is usually carried out in the axial direction and is needed only
if the reconstructed slices are different from the slices used for visualization.
'''
def interpolate_2d(grid, x, y):
    """ 2D linear interpolation of location (x, y) on grid.

    :param grid: image grid where (x, y) is to be interpolated on
    :param x: x coordinate of interpolated location
    :param y: y coordinate of interpolated location
    :return: interpolated intensity value at (x, y)
    """
    # Calculate the four surrounding data points in range [0, 1].
    x_floor = int(x)
    y_floor = int(y)
    x_floor_plus_one = x_floor + 1
    y_floor_plus_one = y_floor + 1
    x_p = x - x_floor
    y_p = y - y_floor

    # Check boundary conditions.
    if x_floor < 0 or x_floor > grid.shape[0] - 1:
        x_floor = None
    if x_floor_plus_one < 0 or x_floor_plus_one > grid.shape[0] - 1:
        x_floor_plus_one = None

    if y_floor < 0 or y_floor > grid.shape[1] - 1:
        y_floor = None
    if y_floor_plus_one < 0 or y_floor_plus_one > grid.shape[1] - 1:
        y_floor_plus_one = None

    # Get function values of the data points and setup function matrix.
    a = grid[x_floor, y_floor] if (x_floor is not None and y_floor is not None) else 0.0
    b = grid[x_floor, y_floor_plus_one] if \
        (x_floor is not None and y_floor_plus_one is not None) else 0.0
    c = grid[x_floor_plus_one, y_floor] if \
        (x_floor_plus_one is not None and y_floor is not None) else 0.0
    d = grid[x_floor_plus_one, y_floor_plus_one] if \
        (x_floor_plus_one is not None and y_floor_plus_one is not None) else 0.0

    #                                       [f(0,0) f(0,1)] [1-y]
    # Calculate Interp value with    [1-x x] [f(1,0) f(1,1)] [ y ]
    val_matrix = np.array([[a, b], [c, d]])

    return np.matmul(np.matmul(np.array([1 - x_p, x_p]), val_matrix), np.transpose(np.array([1 - y_p, y_p])))


def rebin_curved_to_flat_detector(args, proj_curved_helic):
    """ Rebin cylindrically curved detector projections to flat detector projections. Simultaneously, the central
    detector position (det_central_element) is shifted to the real geometric center of the curved detector.

    :param args: required geometry parameters
    :param proj_curved_helic: curved detector projections
    :return: rebinned detector projections
    """
    proj_flat_helic = np.zeros_like(proj_curved_helic, dtype=np.float32)

    # Origin in mm located at source position == focal center of detector [x=column, y=dsd-direction, z=row].
    p_0 = np.array([0., 0., 0.])

    for i_angle in tqdm.tqdm(
        range(proj_curved_helic.shape[0]),
        "Rebin curved to flat detector",
        disable=not is_console_logging_enabled("INFO"),
    ):
        for i_x_det in range(proj_curved_helic.shape[2]):
            for i_z_det in range(proj_curved_helic.shape[1]):
                # Calculate x and z coordinate of flat detector pixel. Y is given by dsd. Consider 0.5 pixel shift.
                x_det = (i_x_det - args.nu / 2) * args.du + 0.5 * args.du
                z_det = (i_z_det - args.nv / 2) * args.dv + 0.5 * args.dv
                p_on_flat_det = np.array([x_det, args.dsd, z_det])

                # Find the position of a ray (hitting a pixel on the virtual flat detector)
                # crossing the curved detector.
                p_on_curved_det = p_0 + (p_on_flat_det / np.linalg.norm(p_on_flat_det)) * args.dsd
                # Find the corresponding angle within the fan via trigonometry.
                phi_on_curved_det = np.arcsin(p_on_curved_det[0] / args.dsd)

                # Create 2D grid of curved detector with angular direction of step size dphi_curved and axial
                # direction v. The center of the virtual flat detector is chosen as the real geometric center of the
                # curved detector. Therefore, the det_central_element is used to shift the curved detector to the
                # correct position.
                dphi_curved = 2 * np.arctan(args.du / (2 * args.dsd))
                i_p_on_curved_det_polar = np.array([phi_on_curved_det / dphi_curved, p_on_curved_det[2] / args.dv]) + \
                                          np.array([args.nu - args.det_central_element[0], args.nv - args.det_central_element[1]])

                p_interp = interpolate_2d(grid=proj_curved_helic[i_angle, :, :],
                                          x=i_p_on_curved_det_polar[1],
                                          y=i_p_on_curved_det_polar[0])

                proj_flat_helic[i_angle, i_z_det, i_x_det] = p_interp

    return proj_flat_helic

def rebin_helical_to_fan_beam_torch(
        proj_helic: np.ndarray,
        angles_count: int,
        angles_per_2pi: int,
        nu: int,
        nv: int,
        dsd: float,
        dso: float,
        du: float,
        dv: float,
        dv_rebinned: float,
        pitch: float,
        z_pos: np.ndarray,
        z_resampled: np.ndarray,
        u_coords: np.ndarray = None,
        v_coords: np.ndarray = None,
        detector_mode: str='curve',
        device: str = 'cuda',
        VERBOSE: bool = False,
        z_batch_size: int = 1,
        angle_batch_size: int = 1,
        delta_z_csv_path: str | Path | None = None,
        ) -> np.ndarray:

    dev = torch.device(device)
    proj_t = torch.from_numpy(np.asarray(proj_helic, dtype=np.float32)).to(dev) # (total_projs, nu, nv)
    if proj_t.shape != torch.Size([angles_count, nu, nv]):
        proj_t = proj_t.permute(0, 2, 1).contiguous()
    z_pos = torch.as_tensor(z_pos, dtype=torch.float32, device=dev)
    rebinned_slices_num = len(z_resampled)
    z_resampled = torch.as_tensor(z_resampled, dtype=torch.float32, device=dev)
    logger.debug(
        "z_pos range: %s to %s, rebinned_slices_num: %s",
        z_pos[0],
        z_pos[-1],
        rebinned_slices_num,
    )

    u_coords = (
        torch.as_tensor(u_coords, dtype=torch.float32, device=dev)
        if u_coords is not None
        else (torch.arange(nu, dtype=torch.float32, device=dev) - nu / 2.0 + 0.5) * du
    )
    v_coords = (
        torch.as_tensor(v_coords, dtype=torch.float32, device=dev)
        if v_coords is not None
        else (torch.arange(nv, dtype=torch.float32, device=dev) - nv / 2.0 + 0.5) * dv
    )

    u2_dsd2 = u_coords ** 2 + dsd ** 2
    cos_num = torch.sqrt(u2_dsd2)     # (nu,)
    if detector_mode == 'flat':
        v_factor_delta_z = u2_dsd2 / (dso * dsd)   # (nu,)
    elif detector_mode == 'curve':
        cos_u = torch.cos(u_coords)
        if bool((torch.abs(cos_u) < 1e-6).any()):
            raise ValueError("Curved-detector fan angles u_coords must satisfy |u| < pi/2")
        v_factor_delta_z = dsd / (dso * cos_u)  # (nu,)
    else:
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")
    
    proj_rebinned = torch.zeros((angles_per_2pi, nu, rebinned_slices_num), dtype=torch.float32, device=dev)
    if delta_z_csv_path is not None:
        closest_proj_indices_all = np.empty(
            (angles_per_2pi, rebinned_slices_num), dtype=np.int64
        )
        closest_source_z_all = np.empty(
            (angles_per_2pi, rebinned_slices_num), dtype=np.float64
        )
        delta_z_all = np.empty(
            (angles_per_2pi, rebinned_slices_num), dtype=np.float64
        )
        z_resampled_csv = z_resampled.detach().cpu().numpy().astype(
            np.float64, copy=False
        )
    
    '''
    the corresponding slices (fan source) positions to the CB source
    in paper rebin 1999: 
    The CB source for this oblique ray-sum is the nearest source location lying directly above or below the fan-source
    '''
    z_batch_size = max(1, int(z_batch_size))
    angle_batch_size = max(1, int(angle_batch_size))
    u_index_all = torch.arange(nu, device=dev)

    v_start = v_coords[0]
    v_end = v_coords[-1]
    u_start = u_coords[0]
    u_end = u_coords[-1]
    if torch.isclose(v_start, v_end):
        raise ValueError("v_coords has zero range")
    if torch.isclose(u_start, u_end):
        raise ValueError("u_coords has zero range")

    # grid_sample input is (N, C, H, W) = (pair_count, 1, nu, nv).
    # Therefore grid[..., 0] is the normalized v coordinate (W), and
    # grid[..., 1] is the normalized u coordinate (H).
    u_norm_1d = 2.0 * (u_coords - u_start) / (u_end - u_start) - 1.0

    for z_batch_start in tqdm(
        range(0, rebinned_slices_num, z_batch_size),
        disable=not is_console_logging_enabled("INFO"),
    ):
        z_batch_end = min(z_batch_start + z_batch_size, rebinned_slices_num)
        z_rebin_batch = z_resampled[z_batch_start:z_batch_end]
        z_rebin_index_batch = torch.arange(z_batch_start, z_batch_end, device=dev)
        n_z_in_z_batch = int(z_rebin_batch.numel())

        for angle_batch_start in range(0, angles_per_2pi, angle_batch_size):
            angle_batch_end = min(angle_batch_start + angle_batch_size, angles_per_2pi)
            angle_index_batch = torch.arange(angle_batch_start, angle_batch_end, device=dev)
            n_angles_in_angle_batch = int(angle_index_batch.numel())

            closest_proj_indices = torch.empty(
                (n_angles_in_angle_batch, n_z_in_z_batch),
                dtype=torch.long,
                device=dev,
            )
            closest_source_z = torch.empty(
                (n_angles_in_angle_batch, n_z_in_z_batch),
                dtype=z_pos.dtype,
                device=dev,
            )

            for local_angle_idx, angle_j in enumerate(angle_index_batch):
                proj_indices_j = torch.arange(
                    int(angle_j.item()),
                    angles_count,
                    angles_per_2pi,
                    device=dev,
                )
                all_source_z_in_this_angle_j = z_pos[proj_indices_j]
                z_dist_j = torch.abs(
                    all_source_z_in_this_angle_j[:, None] - z_rebin_batch[None, :]
                )
                closest_local_idx_j = torch.argmin(z_dist_j, dim=0)
                closest_proj_indices[local_angle_idx] = proj_indices_j[closest_local_idx_j]
                closest_source_z[local_angle_idx] = all_source_z_in_this_angle_j[closest_local_idx_j]

            deltaZ_batch = z_rebin_batch.unsqueeze(0) - closest_source_z # (angle_batch, z_batch)
            if torch.any(torch.abs(deltaZ_batch) > 0.5 * abs(float(pitch))):
                logger.warning(
                    "The distance between a CB source and a virtual fan-source exceeds 0.5P"
                )

            if delta_z_csv_path is not None:
                output_slice = np.s_[
                    angle_batch_start:angle_batch_end,
                    z_batch_start:z_batch_end,
                ]
                closest_proj_indices_all[output_slice] = (
                    closest_proj_indices.detach().cpu().numpy()
                )
                closest_source_z_all[output_slice] = (
                    closest_source_z.detach().cpu().numpy()
                )
                delta_z_all[output_slice] = deltaZ_batch.detach().cpu().numpy()

            pair_count = n_angles_in_angle_batch * n_z_in_z_batch
            deltaZ_pairs = deltaZ_batch.reshape(pair_count)
            v_delta_z_pairs = deltaZ_pairs[:, None] * v_factor_delta_z[None, :] # (pair_count, nu)

            # VERBOSE = True
            if angle_batch_start == 0 and z_batch_start == 0 and VERBOSE:
                import plotly.express as px
                import pandas as pd
                v_delta_z_cpu = v_delta_z_pairs.cpu().numpy()
                v_coords_cpu = v_coords.cpu().numpy()
                u_coords_cpu = u_coords.cpu().numpy()
                logger.debug(
                    "v_delta_z shape: %s, u_coords shape: %s, z_rebin_batch shape: %s",
                    v_delta_z_cpu.shape,
                    u_coords_cpu.shape,
                    z_rebin_batch.shape,
                )
                fig = px.line(pd.DataFrame(
                    {'u': np.tile(u_coords_cpu, pair_count), 
                     'v_delta_z': v_delta_z_cpu.flatten(), 
                     'z_resampled': np.tile(np.repeat(z_rebin_batch.cpu().numpy(), nu), n_angles_in_angle_batch)}), 
                     x='u', y='v_delta_z', 
                     color='z_resampled', 
                     title='v_delta_z vs u — one curve per z_resampled slice')
                v_min = float(v_coords_cpu.min())
                v_max = float(v_coords_cpu.max())
                fig.update_yaxes(range=[v_min, v_max])
                fig.show()
                
            '''--------------- Vectorized interpolation via F.grid_sample -------------------'''
            v_norm = 2.0 * (v_delta_z_pairs - v_start) / (v_end - v_start) - 1.0 # (pair_count, nu)
            u_norm = u_norm_1d.unsqueeze(0).expand(pair_count, -1) # (pair_count, nu)

            grid = torch.stack((v_norm, u_norm), dim=-1).unsqueeze(2) # (pair_count, nu, 1, 2) 2 means (u,v)

            sino_valid = proj_t[closest_proj_indices.reshape(pair_count)] # (pair_count, nu, nv)
            sino_gs = sino_valid.unsqueeze(1) # expand to batch (pair_count, C, H_in, W_in) C=1
            # grid sample:
            # (N, C, H_in, W_in) and grid with shape (N, H_out, W_out, 2) 
            # N=pair_count, C=1, H_in=nu, W_in=nv; H_out=nu, W_out=1
            proj_interp_grid_sample = F.grid_sample(sino_gs, grid, mode='bilinear', padding_mode='zeros', align_corners=True)  
            proj_interp = (
                proj_interp_grid_sample
                .squeeze(1)
                .squeeze(-1)
                .reshape(n_angles_in_angle_batch, n_z_in_z_batch, nu)
                .permute(0, 2, 1)
                .contiguous()
            )
            
            # --- Cosine weighting ---------------------------------------------
            # weight = √(u²+dsd²) / √(u² + v_delta_z² + dsd²)
            # cos_num = √(u²+dsd²) shape: (nu,)
            # weight = cos_num / sqrt(u² + v_delta_z² + dsd²)
            # cos_num shape: (nu,)  v_delta_z shape: (n_angles_in_angle_batch, nu, n_z_in_z_batch)
            # cos_weight shape: (n_angles_in_angle_batch, nu, n_z_in_z_batch) after broadcasting
            v_delta_z = (
                v_delta_z_pairs
                .reshape(n_angles_in_angle_batch, n_z_in_z_batch, nu)
                .permute(0, 2, 1)
                .contiguous()
            )
            if detector_mode == 'flat':
                weighted = (
                    cos_num.unsqueeze(0).unsqueeze(2)
                    / torch.sqrt(u2_dsd2.unsqueeze(0).unsqueeze(2) + v_delta_z ** 2)
                ) * proj_interp
            elif detector_mode == 'curve':
                weighted = (dsd / torch.sqrt(dsd ** 2 + v_delta_z ** 2)) * proj_interp
            else:
                raise ValueError(f"Unsupported detector_mode: {detector_mode}")

            proj_rebinned[
                angle_index_batch[:, None, None],
                u_index_all[None, :, None],
                z_rebin_index_batch[None, None, :],
            ] = weighted
            # pdb.set_trace()

    if delta_z_csv_path is not None:
        csv_path = Path(delta_z_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        half_pitch = 0.5 * abs(float(pitch))
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "angle_phase_index",
                    "z_rebin_index",
                    "closest_projection_index",
                    "z_rebin",
                    "closest_source_z",
                    "delta_z",
                    "abs_delta_z_exceeds_half_pitch",
                ]
            )
            for angle_index in range(angles_per_2pi):
                for z_index in range(rebinned_slices_num):
                    delta_z = float(delta_z_all[angle_index, z_index])
                    writer.writerow(
                        [
                            angle_index,
                            z_index,
                            int(closest_proj_indices_all[angle_index, z_index]),
                            f"{float(z_resampled_csv[z_index]):.12g}",
                            f"{float(closest_source_z_all[angle_index, z_index]):.12g}",
                            f"{delta_z:.12g}",
                            abs(delta_z) > half_pitch,
                        ]
                    )
        logger.info("Saved rebinned-source deltaZ values to: %s", csv_path)

    return proj_rebinned.cpu().numpy()

