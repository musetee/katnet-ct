"""Two-pass bone beam-hardening correction for helical CT (water-precorrected data).

Scanner data are usually water-precorrected: every line integral is linearized as if the
ray had crossed only water. Rays through bone still carry a beam-hardening error, which
shows as dark bands between dense bones. The correction (after Joseph and Spital,
J. Comput. Assist. Tomogr. 2(1), 1978) works in two passes:

1. Reconstruct a coarse first-pass volume, segment bone as an equivalent cortical-bone
   fraction, and forward-project it (diffct) to get the bone path length of every ray.
2. Split each line integral into water and bone path lengths, add the error
   Delta_p(L_water, L_bone) = p_mono(70 keV) - p_poly_wpc from a lookup table, and
   reconstruct again.

The lookup table comes from a 22-bin 120 kVp tungsten spectrum (TASMIP-shaped, 2.5 mm Al +
0.9 mm Ti) and NIST SRD 126 attenuation of water and ICRU-44 cortical bone. It is a
generic stand-in, not a model of any particular scanner, so on clinical data the
correction is approximate.

Command line (Mayo projection DICOMs, WFBP for both passes, flying focal spot not modelled)::

    python -m KatNet.correction.beam_hardening --proj-folder <case>/projection \
        --img-folder <case>/image --output-dir outputs/bhc
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
from scipy.interpolate import CubicSpline

logger = logging.getLogger(__name__)

# NIST SRD 126 (NISTIR 5632, Hubbell & Seltzer) total mass attenuation mu/rho (cm^2/g)
# at standard diagnostic photon energy anchors (keV).
NIST_ENERGIES_KEV = np.array(
    [15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0], dtype=np.float64
)

NIST_MU_OVER_RHO_CM2_G = {
    "water": np.array(
        [1.673, 0.8096, 0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505],
        dtype=np.float64,
    ),
    "cortical_bone_icru44": np.array(
        [9.032, 4.001, 1.331, 0.6655, 0.4242, 0.3148, 0.2229, 0.1855, 0.1480],
        dtype=np.float64,
    ),
    "aluminum": np.array(
        [7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378],
        dtype=np.float64,
    ),
    "titanium": np.array(
        [36.17, 15.98, 4.872, 2.214, 1.213, 0.7615, 0.4052, 0.2724, 0.1651],
        dtype=np.float64,
    ),
}

NIST_AIR_MU_EN_OVER_RHO_CM2_G = np.array(
    [1.334, 0.5389, 0.1537, 0.06833, 0.04098, 0.03041, 0.02407, 0.02325, 0.02496],
    dtype=np.float64,
)

NIST_DENSITIES_G_CM3 = {
    "water": 1.000,
    "cortical_bone_icru44": 1.920,
    "aluminum": 2.700,
    "titanium": 4.510,
}

# 22-bin 120 kVp tungsten-anode (12 deg) TASMIP-shaped analytical stand-in photon
# fluence: Kramers (120 - E)/E bremsstrahlung with tungsten K-alpha (60 keV) and
# K-beta (70 keV) emission lines and 1.6 mm Al inherent tube filtration, binned at
# 5 keV intervals (15..120 keV).
SPECTRUM_ENERGIES_KEV = np.arange(15.0, 125.0, 5.0, dtype=np.float64)  # 22 bins
assert SPECTRUM_ENERGIES_KEV.size == 22

TASMIP_120KVP_RAW_FLUENCE = np.array(
    [
        0.1209,  # 15 keV
        0.6071,  # 20 keV
        0.9125,  # 25 keV
        0.9894,  # 30 keV
        0.9304,  # 35 keV
        0.8400,  # 40 keV
        0.7361,  # 45 keV
        0.6412,  # 50 keV
        0.5531,  # 55 keV
        1.0000,  # 60 keV (W K-alpha 58.0 / 59.3 keV)
        0.4071,  # 65 keV
        0.4679,  # 70 keV (W K-beta 67.2 / 69.1 keV)
        0.2933,  # 75 keV
        0.2460,  # 80 keV
        0.2034,  # 85 keV
        0.1653,  # 90 keV
        0.1309,  # 95 keV
        0.0998,  # 100 keV
        0.0714,  # 105 keV
        0.0455,  # 110 keV
        0.0218,  # 115 keV
        0.0151,  # 120 keV
    ],
    dtype=np.float64,
)


def nist_mu_mm_inv(material: str, energies_kev: np.ndarray | float, density_g_cm3: float | None = None) -> np.ndarray:
    """Log-log interpolated linear attenuation coefficient mu(E) in mm^-1 from NIST SRD 126."""
    if material not in NIST_MU_OVER_RHO_CM2_G:
        raise ValueError(f"Unknown NIST material '{material}'")
    rho = NIST_DENSITIES_G_CM3[material] if density_g_cm3 is None else float(density_g_cm3)
    e = np.asarray(energies_kev, dtype=np.float64)
    log_mu_rho = np.interp(
        np.log(e),
        np.log(NIST_ENERGIES_KEV),
        np.log(NIST_MU_OVER_RHO_CM2_G[material]),
    )
    # cm^-1 * 0.1 = mm^-1
    return 0.1 * rho * np.exp(log_mu_rho)


@dataclass
class PhysicsModel:
    """Frozen single-source NIST SRD 126 + 22-bin 120 kVp TASMIP physics model."""

    energies_kev: np.ndarray
    photon_weights: np.ndarray        # normalized photon-number fractions w_k (sum = 1)
    energy_weights: np.ndarray        # normalized energy-integrating weights w_k * E_k / sum(w_k * E_k)
    mu_water_e: np.ndarray            # mm^-1 at each energy bin (rho=1.000)
    mu_bone_e: np.ndarray             # mm^-1 at each energy bin (ICRU-44 rho=1.920)
    mu_water_70: float                # mm^-1 at 70 keV (reference VMI)
    mu_bone_70: float                 # mm^-1 at 70 keV (ICRU-44 rho=1.920)
    hvl_al_mm: float                  # AAPM/IEC air-kerma aluminum half-value layer (mm Al)
    e_eff_kev: float                  # clinical head-water effective energy (180 mm water, keV)
    e_mean_kev: float                 # photon-fluence-weighted mean energy (keV)
    e_mean_energy_kev: float          # EID energy-weighted mean energy (keV)
    e_eff_al_hvl_kev: float           # Al-HVL monochromatic equivalent energy (keV)
    water_wpc_spline: CubicSpline     # maps p_poly_water -> p_mono_70_water
    water_wpc_max_err_hu: float       # verified roundtrip error across [0, 350] mm
    bhc_l_water_grid: np.ndarray      # [0, 350] mm, step 1.0 mm (water-excluding)
    bhc_l_bone_grid: np.ndarray       # [0, 140] mm, step 0.5 mm (equiv ICRU-44 1.92)
    bhc_delta_p_lut: np.ndarray       # (N_w, N_b): p_mono_70 - p_poly_wpc

    def mu_to_hu(self, mu: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        return 1000.0 * (mu - self.mu_water_70) / self.mu_water_70

    def hu_to_mu(self, hu: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        return self.mu_water_70 * (1.0 + hu / 1000.0)

    def water_precorrect(self, p_poly: np.ndarray, *, view_chunk: int = 256) -> np.ndarray:
        """Apply exact 1D cubic-spline water beam-hardening pre-correction (chunked for low host RAM)."""
        p_arr = np.asarray(p_poly)
        x_max = float(self.water_wpc_spline.x[-1])
        y_max = float(self.water_wpc_spline(x_max))
        slope = float(self.water_wpc_spline(x_max, 1))

        def _eval_block(blk: np.ndarray) -> np.ndarray:
            b64 = np.asarray(blk, dtype=np.float64)
            p_clip = np.clip(b64, 0.0, x_max)
            out_b = self.water_wpc_spline(p_clip)
            hi = b64 > x_max
            if np.any(hi):
                out_b[hi] = y_max + slope * (b64[hi] - x_max)
            return np.maximum(out_b, 0.0)

        if p_arr.ndim >= 2 and p_arr.shape[0] > view_chunk:
            out = np.empty(p_arr.shape, dtype=np.float32)
            for v0 in range(0, p_arr.shape[0], view_chunk):
                v1 = min(v0 + view_chunk, p_arr.shape[0])
                out[v0:v1] = _eval_block(p_arr[v0:v1]).astype(np.float32)
            return out
        return _eval_block(p_arr)

    def forward_polychromatic(
        self,
        l_water_mm: np.ndarray,
        l_bone_eq_mm: np.ndarray,
        *,
        single_70kev: bool = False,
        apply_water_precorrection: bool = True,
        view_chunk: int = 256,
    ) -> np.ndarray:
        """Exact noiseless Beer-Lambert polychromatic projection from material chords (chunked for low RAM)."""
        lw_all = np.asarray(l_water_mm)
        lb_all = np.asarray(l_bone_eq_mm)

        def _eval_block(lw_b: np.ndarray, lb_b: np.ndarray) -> np.ndarray:
            lw = np.asarray(lw_b, dtype=np.float64)
            lb = np.asarray(lb_b, dtype=np.float64)
            if single_70kev:
                return self.mu_water_70 * lw + self.mu_bone_70 * lb
            trans = np.zeros_like(lw, dtype=np.float64)
            for k in range(self.energies_kev.size):
                trans += self.energy_weights[k] * np.exp(-(self.mu_water_e[k] * lw + self.mu_bone_e[k] * lb))
            p_poly = -np.log(np.clip(trans, 1e-30, 1.0))
            return self.water_precorrect(p_poly, view_chunk=view_chunk) if apply_water_precorrection else p_poly

        if lw_all.ndim >= 2 and lw_all.shape[0] > view_chunk:
            out = np.empty(lw_all.shape, dtype=np.float32)
            for v0 in range(0, lw_all.shape[0], view_chunk):
                v1 = min(v0 + view_chunk, lw_all.shape[0])
                out[v0:v1] = _eval_block(lw_all[v0:v1], lb_all[v0:v1]).astype(np.float32)
            return out
        return _eval_block(lw_all, lb_all)

    def lookup_bhc_delta_p(
        self, l_water_excl_mm: np.ndarray, l_bone_eq_mm: np.ndarray, *, view_chunk: int = 256
    ) -> np.ndarray:
        """Bilinear lookup of Delta_p = p_mono_70 - p_poly_wpc on water-excluding LUT (chunked for low RAM)."""
        lw_all = np.asarray(l_water_excl_mm)
        lb_all = np.asarray(l_bone_eq_mm)
        lw_max = float(self.bhc_l_water_grid[-1])
        lb_max = float(self.bhc_l_bone_grid[-1])
        dw = float(self.bhc_l_water_grid[1] - self.bhc_l_water_grid[0])
        db = float(self.bhc_l_bone_grid[1] - self.bhc_l_bone_grid[0])
        nw_lim = self.bhc_l_water_grid.size - 2
        nb_lim = self.bhc_l_bone_grid.size - 2
        lut = self.bhc_delta_p_lut

        def _eval_block(lw_b: np.ndarray, lb_b: np.ndarray) -> np.ndarray:
            lw = np.clip(np.asarray(lw_b, dtype=np.float64), 0.0, lw_max)
            lb = np.clip(np.asarray(lb_b, dtype=np.float64), 0.0, lb_max)
            iw = lw / dw
            ib = lb / db
            i0 = np.clip(np.floor(iw).astype(np.int64), 0, nw_lim)
            j0 = np.clip(np.floor(ib).astype(np.int64), 0, nb_lim)
            fw = iw - i0
            fb = ib - j0
            return (
                (1.0 - fw) * (1.0 - fb) * lut[i0, j0]
                + fw * (1.0 - fb) * lut[i0 + 1, j0]
                + (1.0 - fw) * fb * lut[i0, j0 + 1]
                + fw * fb * lut[i0 + 1, j0 + 1]
            )

        if lw_all.ndim >= 2 and lw_all.shape[0] > view_chunk:
            out = np.empty(lw_all.shape, dtype=np.float32)
            for v0 in range(0, lw_all.shape[0], view_chunk):
                v1 = min(v0 + view_chunk, lw_all.shape[0])
                out[v0:v1] = _eval_block(lw_all[v0:v1], lb_all[v0:v1]).astype(np.float32)
            return out
        return _eval_block(lw_all, lb_all)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source": (
                "NIST SRD 126 (NISTIR 5632) + TASMIP-shaped 120 kVp W-anode analytical stand-in "
                "(Kramers (120-E)/E + W K-alpha/K-beta + 1.6 mm Al inherent)"
            ),
            "filtration": "2.5 mm Al + 0.9 mm Ti",
            "num_bins": int(self.energies_kev.size),
            "energies_kev": [float(x) for x in self.energies_kev],
            "photon_weights": [float(x) for x in self.photon_weights],
            "energy_weights": [float(x) for x in self.energy_weights],
            "mu_water_70_mm_inv": float(self.mu_water_70),
            "mu_bone_icru44_70_mm_inv": float(self.mu_bone_70),
            "derived_70kev_hu": {
                "water_1.000": 0.0,
                "brain_1.035": float(self.mu_to_hu(1.035 * self.mu_water_70)),
                "hemorrhage_1.055": float(self.mu_to_hu(1.055 * self.mu_water_70)),
                "vault_bone_1.65": float(self.mu_to_hu(self.mu_bone_70 * (1.65 / 1.92))),
                "clivus_bone_1.72": float(self.mu_to_hu(self.mu_bone_70 * (1.72 / 1.92))),
                "petrous_bone_1.92": float(self.mu_to_hu(self.mu_bone_70)),
            },
            "hvl_al_mm": float(self.hvl_al_mm),
            "e_eff_kev": float(self.e_eff_kev),
            "e_mean_kev": float(self.e_mean_kev),
            "e_mean_energy_kev": float(self.e_mean_energy_kev),
            "e_eff_al_hvl_kev": float(self.e_eff_al_hvl_kev),
            "water_wpc_max_err_hu": float(self.water_wpc_max_err_hu),
        }


def build_physics_model(al_mm: float = 2.5, ti_mm: float = 0.9) -> PhysicsModel:
    """Build and verify the frozen single-source NIST SRD 126 + 22-bin 120 kVp model."""
    e = SPECTRUM_ENERGIES_KEV.copy()
    mu_w_e = nist_mu_mm_inv("water", e)
    mu_b_e = nist_mu_mm_inv("cortical_bone_icru44", e)
    mu_al_e = nist_mu_mm_inv("aluminum", e)
    mu_ti_e = nist_mu_mm_inv("titanium", e)
    mu_en_air_e = np.exp(
        np.interp(np.log(e), np.log(NIST_ENERGIES_KEV), np.log(NIST_AIR_MU_EN_OVER_RHO_CM2_G))
    )

    # Analytical clinical bowtie-center filtration: 2.5 mm Al + 0.9 mm Ti
    filt_fluence = TASMIP_120KVP_RAW_FLUENCE * np.exp(-(mu_al_e * al_mm + mu_ti_e * ti_mm))
    photon_w = filt_fluence / np.sum(filt_fluence)
    energy_w = (photon_w * e) / np.sum(photon_w * e)
    kerma_w = (photon_w * e * mu_en_air_e) / np.sum(photon_w * e * mu_en_air_e)

    mu_w_70 = float(nist_mu_mm_inv("water", 70.0))
    mu_b_70 = float(nist_mu_mm_inv("cortical_bone_icru44", 70.0))

    # Exact AAPM/IEC air-kerma aluminum HVL via bisection using NIST SRD 126 dry-air mu_en/rho
    def _rel_al_kerma(t_mm: float) -> float:
        return float(np.sum(kerma_w * np.exp(-mu_al_e * t_mm)))

    lo, hi = 0.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _rel_al_kerma(mid) > 0.5:
            lo = mid
        else:
            hi = mid
    hvl_al_mm = 0.5 * (lo + hi)
    mu_al_eff = math.log(2.0) / hvl_al_mm
    al_grid = nist_mu_mm_inv("aluminum", NIST_ENERGIES_KEV)
    e_eff_al_hvl_kev = float(
        np.exp(np.interp(np.log(mu_al_eff), np.log(al_grid[::-1]), np.log(NIST_ENERGIES_KEV[::-1])))
    )

    # Clinical CT head effective energy (180 mm water head diameter): mu_water(E_eff) == -ln(T_w(180mm)) / 180mm
    t_head_water = float(np.sum(energy_w * np.exp(-mu_w_e * 180.0)))
    mu_w_head_eff = -math.log(max(t_head_water, 1e-30)) / 180.0
    w_grid = nist_mu_mm_inv("water", NIST_ENERGIES_KEV)
    e_eff_kev = float(
        np.exp(np.interp(np.log(mu_w_head_eff), np.log(w_grid[::-1]), np.log(NIST_ENERGIES_KEV[::-1])))
    )
    e_mean_kev = float(np.sum(photon_w * e))
    e_mean_energy_kev = float(np.sum(energy_w * e))

    # Exact 1D cubic-spline water pre-correction over L_water in [0, 350] mm
    l_knots = np.linspace(0.0, 350.0, 701, dtype=np.float64)
    p_mono_knots = mu_w_70 * l_knots
    t_poly_knots = np.sum(energy_w[:, None] * np.exp(-mu_w_e[:, None] * l_knots[None, :]), axis=0)
    p_poly_knots = -np.log(np.clip(t_poly_knots, 1e-30, 1.0))
    water_spline = CubicSpline(p_poly_knots, p_mono_knots, bc_type="not-a-knot")

    # Verify water pre-correction roundtrip residual at strict midpoints between spline knots (0.5 mm step -> 0.25, 0.75, ...)
    l_test = np.arange(0.25, 349.8, 0.5, dtype=np.float64)
    t_test = np.sum(energy_w[:, None] * np.exp(-mu_w_e[:, None] * l_test[None, :]), axis=0)
    p_wpc_test = water_spline(-np.log(t_test))
    err_hu = np.abs(p_wpc_test - mu_w_70 * l_test) / (mu_w_70 * np.maximum(l_test, 50.0)) * 1000.0
    max_err_hu = float(np.max(err_hu))

    # Precompute 2D water-excluding bone BHC lookup table:
    # Delta_p(L_water_excl, L_bone_eq) = p_mono_70(L_w, L_b) - p_poly_wpc(L_w, L_b)
    bhc_lw = np.arange(0.0, 350.5, 1.0, dtype=np.float64)  # 351 points
    bhc_lb = np.arange(0.0, 140.25, 0.5, dtype=np.float64)  # 281 points
    lw_g, lb_g = np.meshgrid(bhc_lw, bhc_lb, indexing="ij")
    p_mono_2d = mu_w_70 * lw_g + mu_b_70 * lb_g
    trans_2d = np.zeros_like(lw_g, dtype=np.float64)
    for k in range(e.size):
        trans_2d += energy_w[k] * np.exp(-(mu_w_e[k] * lw_g + mu_b_e[k] * lb_g))
    p_poly_2d = -np.log(np.clip(trans_2d, 1e-30, 1.0))
    p_poly_wpc_2d = np.clip(p_poly_2d, 0.0, float(p_poly_knots[-1]))
    # Handle values beyond 350 mm water spline range smoothly via linear tail
    wpc_2d = water_spline(p_poly_wpc_2d)
    hi_mask = p_poly_2d > float(p_poly_knots[-1])
    if np.any(hi_mask):
        tail_slope = float(water_spline(float(p_poly_knots[-1]), 1))
        wpc_2d[hi_mask] = float(water_spline(float(p_poly_knots[-1]))) + tail_slope * (
            p_poly_2d[hi_mask] - float(p_poly_knots[-1])
        )
    delta_p_lut = p_mono_2d - wpc_2d

    return PhysicsModel(
        energies_kev=e,
        photon_weights=photon_w,
        energy_weights=energy_w,
        mu_water_e=mu_w_e,
        mu_bone_e=mu_b_e,
        mu_water_70=mu_w_70,
        mu_bone_70=mu_b_70,
        hvl_al_mm=hvl_al_mm,
        e_eff_kev=e_eff_kev,
        e_mean_kev=e_mean_kev,
        e_mean_energy_kev=e_mean_energy_kev,
        e_eff_al_hvl_kev=e_eff_al_hvl_kev,
        water_wpc_spline=water_spline,
        water_wpc_max_err_hu=max_err_hu,
        bhc_l_water_grid=bhc_lw,
        bhc_l_bone_grid=bhc_lb,
        bhc_delta_p_lut=delta_p_lut,
    )


def project_diffct_bone_fraction(
    f_bone_vol: np.ndarray,
    geometry: SimpleNamespace,
    parser: SimpleNamespace,
    voxel_size_mm: float,
    *,
    device: torch.device | str = "cpu",
    volume_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Forward-project Pass-1 segmented water-displacement bone fraction via diffct.Projector."""
    from KatNet.baseline.recon_sirt import build_projector

    dev = torch.device(device)
    backend = "auto" if dev.type == "cuda" else "torch"
    vol_t = torch.as_tensor(f_bone_vol, device=dev, dtype=torch.float32)
    proj = build_projector(
        geometry,
        parser,
        tuple(vol_t.shape),
        float(voxel_size_mm),
        np.asarray(volume_center, dtype=np.float64),
        dev,
        apply_ffs=False,
        backend=backend,
    )
    with torch.inference_mode():
        # diffct.Projector.project returns (N_views, cols, rows) -> transpose to (N_views, rows, cols)
        sino_cr = proj.project(vol_t)
    return sino_cr.transpose(-2, -1).detach().cpu().numpy().astype(np.float32)


def segment_water_displacement_bone_fraction(
    mu_vol: np.ndarray,
    physics: PhysicsModel,
    *,
    bone_threshold_hu: float = 300.0,
    bone_sigmoid_width_hu: float = 50.0,
) -> np.ndarray:
    """Equivalent cortical-bone volume fraction (ICRU-44, 1.92 g/cm^3) by water displacement, soft-thresholded in HU."""
    mu64 = np.asarray(mu_vol, dtype=np.float64)
    hu = physics.mu_to_hu(mu64)
    sig = 1.0 / (1.0 + np.exp(-np.clip((hu - bone_threshold_hu) / bone_sigmoid_width_hu, -40.0, 40.0)))
    f_bone = np.clip((mu64 - physics.mu_water_70) / (physics.mu_bone_70 - physics.mu_water_70), 0.0, 1.5) * sig
    return f_bone.astype(np.float32)


# ---------------------------------------------------------------------------
# Two-pass correction
# ---------------------------------------------------------------------------

def correct_bone_beam_hardening(
    sinogram: np.ndarray,
    bone_path_mm: np.ndarray,
    physics: PhysicsModel,
    *,
    line_integral_scale: float = 1.0,
    view_chunk: int = 256,
) -> tuple[np.ndarray, float]:
    """Add the bone beam-hardening error to water-precorrected line integrals.

    ``bone_path_mm`` is the equivalent cortical-bone path of every ray (same shape as
    ``sinogram``). ``line_integral_scale`` converts the data to 70 keV units
    (``physics.mu_water_70 / mu_water_of_the_data``); the correction is converted back.
    Returns the corrected sinogram and the largest correction (70 keV units).
    """
    g_in = np.asarray(sinogram, dtype=np.float32)
    l_bone = np.asarray(bone_path_mm)
    scale = float(line_integral_scale)
    g_corr = np.empty_like(g_in, dtype=np.float32)
    delta_p_max = 0.0
    for v0 in range(0, g_in.shape[0], view_chunk):
        v1 = min(v0 + view_chunk, g_in.shape[0])
        lb_blk = l_bone[v0:v1].astype(np.float64)
        g_blk = g_in[v0:v1].astype(np.float64) * scale
        lw_blk = np.clip((g_blk - physics.mu_bone_70 * lb_blk) / physics.mu_water_70, 0.0, 350.0)
        dp_blk = physics.lookup_bhc_delta_p(lw_blk, lb_blk, view_chunk=view_chunk).astype(np.float32)
        if dp_blk.size > 0:
            delta_p_max = max(delta_p_max, float(np.max(dp_blk)))
        g_corr[v0:v1] = g_in[v0:v1] + (dp_blk if scale == 1.0 else dp_blk / np.float32(scale))
    return g_corr, delta_p_max


def reconstruct_two_pass_bhc(
    sinogram: np.ndarray,
    geometry_pass1: SimpleNamespace,
    geometry_out: SimpleNamespace,
    parser: SimpleNamespace,
    physics: PhysicsModel,
    recon_fn: Callable[[np.ndarray, SimpleNamespace], np.ndarray],
    *,
    device: torch.device | str = "cpu",
    pass1_volume_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    line_integral_scale: float = 1.0,
    bone_threshold_hu: float = 300.0,
    bone_sigmoid_width_hu: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Two-pass bone beam-hardening correction around any reconstruction ``recon_fn``.

    ``geometry_pass1`` is the scan geometry with a coarse cubic first-pass image grid
    (``x/y/z_coord`` ascending, equal spacing, centred on ``pass1_volume_center`` in
    (x, y, z) order) that covers every ray's path through the patient, e.g. from
    :func:`pass1_geometry`. ``recon_fn(sinogram, geometry)`` returns attenuation on that
    geometry's grid in the data's units; ``line_integral_scale`` converts them to 70 keV.
    """
    scale = float(line_integral_scale)
    x_coord = np.asarray(geometry_pass1.x_coord, dtype=np.float64)
    pass1_voxel_mm = abs(float(x_coord[1] - x_coord[0]))

    mu_p1 = recon_fn(sinogram, geometry_pass1)
    f_bone = segment_water_displacement_bone_fraction(
        mu_p1 if scale == 1.0 else mu_p1 * scale, physics,
        bone_threshold_hu=bone_threshold_hu, bone_sigmoid_width_hu=bone_sigmoid_width_hu,
    )
    pass1_shape = list(mu_p1.shape)
    del mu_p1
    l_bone_eq = np.clip(
        project_diffct_bone_fraction(f_bone.astype(np.float32), geometry_pass1, parser, pass1_voxel_mm,
                                     device=device, volume_center=pass1_volume_center),
        0.0,
        140.0,
    )
    l_bone_max = float(np.max(l_bone_eq))
    g_corr, delta_p_max = correct_bone_beam_hardening(sinogram, l_bone_eq, physics, line_integral_scale=scale)
    del l_bone_eq
    mu_p2 = recon_fn(g_corr, geometry_out)
    del g_corr
    diag = {
        "pass1_shape": pass1_shape,
        "pass1_voxel_mm": float(pass1_voxel_mm),
        "pass1_z_span_mm": [float(geometry_pass1.z_coord[0]), float(geometry_pass1.z_coord[-1])],
        "l_bone_eq_max_mm": l_bone_max,
        "delta_p_max": delta_p_max,
    }
    return mu_p2, diag


def pass1_geometry(geometry: SimpleNamespace, *, voxel_mm: float = 1.5,
                   z_margin_mm: float = 30.0) -> tuple[SimpleNamespace, tuple[float, float, float]]:
    """Copy of a scan geometry with a coarse cubic first-pass grid for :func:`reconstruct_two_pass_bhc`.

    In-plane the grid covers the scanner's field of view (radius ``sod * sin(fan half-angle)``);
    along z it covers the output slices plus ``z_margin_mm`` on each side, enough for the rays
    that reconstruct those slices. Returns the geometry and the grid centre (x, y, z).
    """
    columns = np.abs(np.asarray(geometry.col_coords, dtype=np.float64))
    fan = float(columns.max()) + 0.5 * float(geometry.detector_psize_u)
    radius = float(geometry.sod) * math.sin(min(fan, 0.5 * math.pi))
    n_xy = 2 * int(math.ceil(radius / voxel_mm))
    xy = voxel_mm * (np.arange(n_xy, dtype=np.float64) - 0.5 * (n_xy - 1))
    z_out = np.asarray(geometry.z_coord, dtype=np.float64)
    z_lo, z_hi = float(z_out.min()) - z_margin_mm, float(z_out.max()) + z_margin_mm
    n_z = int(math.ceil((z_hi - z_lo) / voxel_mm)) + 1
    z = z_lo + voxel_mm * np.arange(n_z, dtype=np.float64)
    out = SimpleNamespace(**vars(geometry))
    out.x_coord, out.y_coord, out.z_coord = xy.copy(), xy.copy(), z
    out.phantom_voxel_size_xy = voxel_mm
    out.phantom_voxel_size_z = voxel_mm
    return out, (0.0, 0.0, 0.5 * (float(z[0]) + float(z[-1])))


# ---------------------------------------------------------------------------
# Command line: Mayo projection DICOMs -> bone-corrected WFBP volume in HU
# ---------------------------------------------------------------------------

def bhc_recon(args: argparse.Namespace) -> Path:
    """Load the scan, run two-pass bone correction with WFBP for both passes, save the HU volume."""
    from KatNet.baseline.recon_sirt import _postprocess, load_scan, save_reconstruction
    from KatNet.baseline.recon_wfbp import ascending_view_order, reconstruct_stierstorfer_wfbp

    if args.gpu_id < 0:
        raise ValueError("--gpu-id must be nonnegative")
    device = f"cuda:{args.gpu_id}"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    sinogram, _, geometry, proj_parser = load_scan(args)
    physics = build_physics_model()
    scale = physics.mu_water_70 / float(geometry.hu_factor)

    def wfbp(sino: np.ndarray, geom: SimpleNamespace) -> np.ndarray:
        ordered_sino, ordered_geom = ascending_view_order(sino, geom)
        volume, _ = reconstruct_stierstorfer_wfbp(ordered_sino, ordered_geom, device=device,
                                                  q_param=args.wfbp_q, window=args.filter_name)
        del ordered_sino
        torch.cuda.empty_cache()
        return volume

    geom_p1, center = pass1_geometry(geometry, voxel_mm=args.pass1_voxel_mm, z_margin_mm=args.pass1_z_margin_mm)
    volume, diag = reconstruct_two_pass_bhc(
        sinogram, geom_p1, geometry, proj_parser, physics, wfbp, device=device, pass1_volume_center=center,
        line_integral_scale=scale, bone_threshold_hu=args.bone_threshold_hu,
    )
    recon = _postprocess(volume, geometry, args)
    reconstruction_path = save_reconstruction(recon, output_dir, args, prefix="wfbp_bhc")
    summary = {
        "algorithm": "two-pass bone beam-hardening correction, WFBP for both passes",
        "projection_folder": str(args.proj_folder),
        "reconstruction_output": str(reconstruction_path),
        "shape": list(recon.shape),
        "hu_calibration": not args.no_hu_calibration,
        "line_integral_scale_to_70kev": scale,
        "physics": physics.to_summary_dict(),
        "flying_focal_spot": "not modelled",
        "total_seconds": time.perf_counter() - start,
        **diag,
    }
    (output_dir / "bhc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Bone beam-hardening correction done in %.1f s (largest correction %.4f)",
                summary["total_seconds"], diag["delta_p_max"])
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    from KatNet.baseline.recon_sirt import add_scan_arguments
    from KatNet.logging_utils import add_logging_arguments

    parser = argparse.ArgumentParser(
        description="Two-pass bone beam-hardening correction with helical WFBP (flying focal spot not modelled)"
    )
    add_scan_arguments(parser, "outputs/bhc_recon")
    parser.add_argument("--filter-name", default="none", choices=("none", "ram-lak", "shepp-logan", "cosine", "hann"),
                        help="WFBP ramp window for both passes (default: none)")
    parser.add_argument("--wfbp-q", type=float, default=0.6, help="WFBP Q weight (default: 0.6)")
    parser.add_argument("--pass1-voxel-mm", type=float, default=1.5, help="First-pass voxel size in mm (default: 1.5)")
    parser.add_argument("--pass1-z-margin-mm", type=float, default=30.0,
                        help="First-pass grid extends this far beyond the output slices (default: 30)")
    parser.add_argument("--bone-threshold-hu", type=float, default=300.0,
                        help="Centre of the soft bone threshold, 70 keV HU (default: 300)")
    add_logging_arguments(parser)
    return parser


def main() -> None:
    from KatNet.logging_utils import configure_logging_from_args

    args = build_parser().parse_args()
    log_path = configure_logging_from_args(args, default_log_file=Path(args.output_dir) / "katnet.log")
    if log_path is not None:
        logger.info("Diagnostic log: %s", log_path)
    bhc_recon(args)


if __name__ == "__main__":
    main()
