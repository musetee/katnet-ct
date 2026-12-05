import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
import logging
import pdb
from KatNet.utils import ScanGeometry, build_helical_rays
from KatNet.logging_utils import is_console_logging_enabled
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


logger = logging.getLogger(__name__)

def differentiate_noo2007_gpu(
        projections: np.ndarray=np.zeros((2016, 144, 1376)),
        delta_s=1.0,
        nu=1376,
        nv=144,
        d_u =1.0,
        d_v =1.0,
        col_coords = np.array([]),
        row_coords = np.array([]),
        SDD=1000.0, 
        SOD=500.0,
        lambdas = np.array([]),
        z_pos = np.array([]),
        epsilon=0.5,
        batch_size=256,
        detector_mode = 'curve',
        device=torch.device('cpu'),
    ) -> torch.Tensor:

    dtype = torch.float32

    N_lambda, N_w, N_alpha = projections.shape
    projections_t = torch.as_tensor(projections, dtype=dtype, device='cpu')
    lambdas_t = torch.as_tensor(lambdas, dtype=dtype, device=device)
    col_coords_t = torch.as_tensor(col_coords, dtype=dtype, device=device) 
    row_coords_t = torch.as_tensor(row_coords, dtype=dtype, device=device)
    
    row_transposed = row_coords_t[:, torch.newaxis] # shape (143, 1)
    col_sqr = torch.zeros_like(projections_t[0, :, :], dtype=torch.float32, device=device) + col_coords_t ** 2
    row_sqr = torch.zeros_like(projections_t[0, :, :], dtype=torch.float32, device=device) + row_transposed ** 2
    sqrt_term = torch.sqrt(torch.tensor(SDD**2 + row_sqr + col_sqr, dtype=torch.float32, device='cpu')) if detector_mode=='flat' else torch.sqrt(torch.tensor(SDD**2 + row_sqr, dtype=torch.float32, device='cpu')) # shape (N_w, N_alpha)

    projections_t = projections_t.permute(0, 2, 1) # transpose to (N_lambda, N_alpha, N_w)

    logger.debug("delta_s: %s", delta_s)
    logger.debug("lambdas shape: %s", tuple(lambdas_t.shape))

    geometry = ScanGeometry( sod=SOD, sdd=SDD, detector_cols=nu, detector_rows=nv, detector_psize_u=d_u, detector_psize_w=d_v, )
    z_pos=torch.from_numpy(z_pos).to(device)
    origins_expanded = torch.zeros((N_lambda, nu, nv, 3), dtype=dtype, device=device)
    alpha_vectors = torch.zeros((N_lambda, nu, nv, 3), dtype=dtype, device=device)
    e_u = torch.zeros((N_lambda, 3), dtype=dtype, device=device)
    e_v = torch.zeros((N_lambda, 3), dtype=dtype, device=device)
    e_w = torch.zeros((N_lambda, 3), dtype=dtype, device=device)

    with torch.no_grad():
        for angle_idx in range(N_lambda):
            angle_i = lambdas_t[angle_idx].unsqueeze(0) # shape (1,)
            z_i = z_pos[angle_idx].unsqueeze(0) # shape (1,)
            origins_i, directions_i, e_u_i, e_v_i, e_w_i = build_helical_rays(angles=angle_i, z_pos=z_i, geometry=geometry, device=device,)
            origins_expanded[angle_idx] = origins_i.view(nu, nv, 3) # shape (nu, nv, 3)
            alpha_vectors[angle_idx] = directions_i.view(nu, nv, 3) # shape (nu, nv, 3)
            e_u[angle_idx] = e_u_i # shape (3,)
            e_v[angle_idx] = e_v_i # shape (3,)
            e_w[angle_idx] = e_w_i # shape (3,)

    source_pos = origins_expanded[:, 0, 0, :] # (N_lambda, 3)

    g_prime = torch.zeros_like(projections_t, device='cpu')
    
    '''
    from formula 24 25 26:
    g' = (g_eps_plus - g_eps_minus) / (2 * epsilon * delta_s)
    g_eps_plus = (1 - epsilon) * g_val_plus_a + epsilon * g_val_plus_a_plus
    g_eps_minus = (1 - epsilon) * g_val_minus_a + epsilon * g_val_minus_a_minus
    '''

    for start in tqdm(
        range(1, N_lambda - 1, batch_size),
        disable=not is_console_logging_enabled("INFO"),
    ):
        end = min(start + batch_size, N_lambda - 1)

        a_plus = source_pos[start + 1:end + 1][:, None, None, :] # shape (batch_size, 1, 1, 3)
        a_minus = source_pos[start - 1:end - 1][:, None, None, :] # shape (batch_size, 1, 1, 3)
        a_current = source_pos[start:end][:, None, None, :] # shape (batch_size, 1, 1, 3)

        # between a_current and a_plus, use epsilon to interpolate a_eps_plus
        a_eps_plus = (1.0 - float(epsilon)) * a_current + float(epsilon) * a_plus # shape (batch_size, 1, 1, 3)
        a_eps_minus = (1.0 - float(epsilon)) * a_current + float(epsilon) * a_minus

        # calculate b(lambda, alpha) according to (26)
        n = torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device)
        alpha_vec_current = alpha_vectors[start:end] # shape (batch_size, nu, nv, 3)
        dot = torch.matmul(alpha_vec_current, n) # dot=alpha*n, shape (batch_size, nu, nv)
        dot = dot[:, :, :, None] # shape (batch_size, nu, nv, 1) for broadcasting
        vector_ = alpha_vec_current - dot * n # shape (batch_size, nu, nv, 3)
        
        z_batch = z_pos[start:end] # shape (batch_size,)
        # use z_batch as the z coordinate of x_0, and the x,y coordinates are 0
        x_0 = torch.zeros((end-start, 1, 1, 3), dtype=dtype, device=device)
        x_0[:, :, :, 2] = z_batch[:, None, None] # shape (batch_size, 1, 1, 3)

        # shape (batch_size, nu, nv, 3)
        b_eps_plus = a_eps_plus + ((x_0 - a_eps_plus) * vector_).sum(dim=-1).unsqueeze(-1)/((1.0 - dot ** 2).clamp_min(1e-8)) * alpha_vec_current 
        b_eps_minus = a_eps_minus + ((x_0 - a_eps_minus) * vector_).sum(dim=-1).unsqueeze(-1)/((1.0 - dot ** 2).clamp_min(1e-8)) * alpha_vec_current

        # shape (batch_size, nu, nv, 3)
        dir_plus_a_plus = b_eps_plus - a_plus 
        dir_plus_a = b_eps_plus - a_current
        dir_minus_a_minus = b_eps_minus - a_minus
        dir_minus_a = b_eps_minus - a_current

        # shape (batch_size, nu, nv, 3)
        b_plus_a_plus = dir_plus_a_plus / torch.linalg.norm(dir_plus_a_plus, dim=3, keepdim=True).clamp_min(1e-8) 
        b_plus_a_current = dir_plus_a / torch.linalg.norm(dir_plus_a, dim=3, keepdim=True).clamp_min(1e-8)
        b_minus_a_minus = dir_minus_a_minus / torch.linalg.norm(dir_minus_a_minus, dim=3, keepdim=True).clamp_min(1e-8)
        b_minus_a_current = dir_minus_a / torch.linalg.norm(dir_minus_a, dim=3, keepdim=True).clamp_min(1e-8)

        g_plus = projections_t[start + 1:end + 1].to(device) # shape (batch_size, N_alpha, N_w)
        g_minus = projections_t[start - 1:end - 1].to(device) # shape (batch_size, N_alpha, N_w)
        g_current = projections_t[start:end].to(device) # shape (batch_size, N_alpha, N_w)

        e_u_plus = e_u[start + 1:end + 1][:, None, None, :] # shape (batch_size, 1, 1, 3)
        e_u_minus = e_u[start - 1:end - 1][:, None, None, :]
        e_v_plus = e_v[start + 1:end + 1][:, None, None, :]
        e_v_minus = e_v[start - 1:end - 1][:, None, None, :]
        e_w_plus = e_w[start + 1:end + 1][:, None, None, :]
        e_w_minus = e_w[start - 1:end - 1][:, None, None, :]
        
        def interpolate_g_new_alpha(g_input, e_u_input, e_v_input, e_w_input, alpha_input):
            # Implementation for finding u, v coordinates for the new alpha
            u_output = -SDD * torch.sum(alpha_input * e_u_input, dim=-1)/torch.sum(alpha_input * e_w_input, dim=-1) # shape (batch_size, nu, nv)
            v_output = -SDD * torch.sum(alpha_input * e_v_input, dim=-1)/torch.sum(alpha_input * e_w_input, dim=-1) # shape (batch_size, nu, nv)
            # Now we have the (u, v) coordinates, we can use grid_sample to interpolate g_input
            # g_input is of shape (batch_size, N_w, N_alpha)
            # We need to convert (u_output, v_output) to the normalized grid coordinates for grid_sample
            u_norm = (u_output - col_coords_t[0]) / (col_coords_t[-1] - col_coords_t[0]) * 2 - 1 # normalize to [-1, 1]
            v_norm = (v_output - row_coords_t[0]) / (row_coords_t[-1] - row_coords_t[0]) * 2 - 1 # normalize to [-1, 1]
            grid = torch.stack((v_norm, u_norm), dim=-1) # shape (batch_size, nu, nv, 2)
            assert g_input.shape[1] == N_alpha and g_input.shape[2] == N_w, f"Expected g_input shape (batch_size, {N_alpha}, {N_w}), got {g_input.shape}"
            g_interpolated = F.grid_sample(g_input.unsqueeze(1), grid, align_corners=True) # shape (batch_size, 1, nv, nu).
            return g_interpolated.squeeze(1) # shape (batch_size, nu, nv)

        g_current_b_plus_a_current = interpolate_g_new_alpha(g_current, e_u_plus, e_v_plus, e_w_plus, b_plus_a_current)
        g_plus_b_plus_a_plus = interpolate_g_new_alpha(g_plus, e_u_plus, e_v_plus, e_w_plus, b_plus_a_plus)
        g_current_b_minus_a_current = interpolate_g_new_alpha(g_current, e_u_minus, e_v_minus, e_w_minus, b_minus_a_current)
        g_minus_b_minus_a_minus = interpolate_g_new_alpha(g_minus, e_u_minus, e_v_minus, e_w_minus, b_minus_a_minus)

        g_eps_plus = (1.0 - float(epsilon)) * g_current_b_plus_a_current + float(epsilon) * g_plus_b_plus_a_plus
        g_eps_minus = (1.0 - float(epsilon)) * g_current_b_minus_a_current + float(epsilon) * g_minus_b_minus_a_minus
        result_batch = (g_eps_plus - g_eps_minus) / (2.0 * float(epsilon) * float(delta_s))
        g_prime[start:end] = result_batch.detach().cpu()
    g_prime = g_prime.permute(0, 2, 1) # transpose back to (N_lambda, N_w, N_alpha)
    g_prime = g_prime * SDD / sqrt_term # apply the weighting factor from formula (67)

    assert g_prime.shape[1]==nv and g_prime.shape[2]==nu, f"Expected output shape (N_lambda, {nv}, {nu}), got {g_prime.shape}"
    return g_prime

class DifferentiableCF1FlatNoo2007(nn.Module):
    def __init__(
        self,
        detector_cols: int,
        detector_rows: int,
        detector_cols_center,
        detector_rows_center,
        pitch_per_angle: float,
        total_projs: int,
        delta_s: float,
        detector_psize_u: float,
        detector_psize_w: float,
        col_coords: np.ndarray,
        row_coords: np.ndarray,
        sdd: float,
        sod: float,
        source_pos: np.ndarray,
        detector_mode: str = "curve",
        batch_size: int = 128,
        epsilon: float = 0.125,
    ):
        super().__init__()
        self.batch_size = int(batch_size)
        self.epsilon = float(epsilon)
        self.detector_cols = int(detector_cols)
        self.detector_rows = int(detector_rows)
        self.detector_cols_center = detector_cols_center
        self.detector_rows_center = detector_rows_center
        self.pitch_per_angle = float(pitch_per_angle)
        self.total_projs = int(total_projs)
        self.delta_s = float(delta_s)
        self.detector_psize_u = float(detector_psize_u)
        self.detector_psize_w = float(detector_psize_w)
        self.col_coords = np.asarray(col_coords, dtype=np.float32)
        self.row_coords = np.asarray(row_coords, dtype=np.float32)
        self.sdd = float(sdd)
        self.sod = float(sod)
        self.source_pos = np.asarray(source_pos)
        self.cf1_col_coords = self.col_coords
        self.cf1_row_coords = self.row_coords
        self.detector_mode = detector_mode

    def forward(
        self,
        sinogram: torch.Tensor,
        compute_device: Optional[str | torch.device] = None,
        cf1_output_on_cpu: bool = False,
        gantry_begin_z: float = 0.0,
    ):
        compute_device = torch.device(compute_device) if compute_device is not None else sinogram.device
        sinogram = sinogram.to(dtype=torch.float32)

        z_pos = np.asarray(
            np.arange(self.total_projs) * self.pitch_per_angle + gantry_begin_z,
            dtype=np.float32,
        )
        g1 = differentiate_noo2007_gpu(
            sinogram.detach().cpu().numpy(),
            batch_size=self.batch_size,
            delta_s=self.delta_s,
            nu=self.detector_cols,
            nv=self.detector_rows,
            d_u=self.detector_psize_u,
            d_v=self.detector_psize_w,
            col_coords=self.col_coords,
            row_coords=self.row_coords,
            SDD=self.sdd,
            SOD=self.sod,
            lambdas=self.source_pos,
            z_pos=z_pos,
            epsilon=self.epsilon,
            device=compute_device,
            detector_mode=self.detector_mode,
        )
        g1_t = g1 if isinstance(g1, torch.Tensor) else torch.as_tensor(g1, device=compute_device)
        g1_out = g1_t.cpu() if cf1_output_on_cpu else g1_t
        return g1_out
