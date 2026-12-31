"""v1.5 distance-adaptive alpha0 copy of the sealed Hermite Spectral-TGV2/TV1 solvers.

Based on sealed v1.2 hermite_tgv2_2d.py; only the TGV2 q-prox/objective alpha0 weighting
was generalized to an optional spatial map. The original sealed file remains untouched.

Original sealed docstring:
2D Coupled Hermite Spectral-TGV2 and Hermite-TV1 Solvers (v3.2 — Dev Mechanism Diagnostic).

Enhancements over v3.1:
- Independent channel Huber toggles (`use_huber_val`, `use_huber_grad`) enabling the exact 6-arm
  causal diagnostic:
    * TV1-L2, TV1-Huber
    * TGV2-L2, TGV2-ValHuber (w0 Huber, wg=mg fixed), TGV2-GradHuber (w0=m0 fixed, wg Huber), TGV2-Huber
- Exact per-group normalized ADMM primal residuals (`norm_res_u0`, `norm_res_ug`, `norm_res_p`,
  `norm_res_q`, `norm_primal_max`) and normalized `norm_aux_proxy`.
- Explicit coupling gap tracking on the unpadded inner domain:
    * `gap_v_gradphi_rms`, `gap_v_gradphi_rel` (||v - grad(phi)||)
    * `gap_q_Ev_rms`, `gap_q_Ev_rel` (||E(v) - q||)
- True channel-matched objective logged at every checkpoint (including intermediate checkpoints for
  single-round L2 runs so L2 and Huber trajectories are directly comparable).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class SolverConfig:
    dx: float = 0.5
    lam_g: float = 0.35
    alpha1: float = 0.08
    alpha0: float = 0.16
    rho_d: float = 1.0
    rho_g: float = 0.5
    rho_1: float = 0.5
    rho_0: float = 0.5
    irls_rounds: int = 3
    admm_iters: int = 45
    huber_d0: float = 0.25   # meters
    huber_dg: float = 0.20   # dimensionless slope (dz/dx)
    use_huber: bool = True
    use_huber_val: Optional[bool] = None
    use_huber_grad: Optional[bool] = None
    pad: int = 16

    def resolve_huber_flags(self) -> Tuple[bool, bool]:
        hv = self.use_huber if self.use_huber_val is None else bool(self.use_huber_val)
        hg = self.use_huber if self.use_huber_grad is None else bool(self.use_huber_grad)
        return hv, hg


def _validate_and_split_budget(admm_iters: int, irls_rounds: int, any_huber: bool) -> Tuple[int, List[int]]:
    if admm_iters <= 0:
        raise ValueError(f"admm_iters must be positive, got {admm_iters}")
    if irls_rounds <= 0:
        raise ValueError(f"irls_rounds must be positive, got {irls_rounds}")
    n_rounds = int(irls_rounds) if any_huber else 1
    if admm_iters < n_rounds:
        raise ValueError(
            f"admm_iters ({admm_iters}) must be >= n_rounds ({n_rounds}) to strictly honor total budget"
        )
    base = admm_iters // n_rounds
    rem = admm_iters % n_rounds
    plan = [base + (1 if r < rem else 0) for r in range(n_rounds)]
    assert sum(plan) == admm_iters
    return n_rounds, plan


def grad_fwd(u: np.ndarray, dx: float) -> Tuple[np.ndarray, np.ndarray]:
    gx = (np.roll(u, -1, axis=1) - u) / dx
    gy = (np.roll(u, -1, axis=0) - u) / dx
    return gx, gy


def sym_grad_fwd(vx: np.ndarray, vy: np.ndarray, dx: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    qxx = (np.roll(vx, -1, axis=1) - vx) / dx
    qyy = (np.roll(vy, -1, axis=0) - vy) / dx
    qxy = 0.5 * ((np.roll(vx, -1, axis=0) - vx) / dx + (np.roll(vy, -1, axis=1) - vy) / dx)
    return qxx, qyy, qxy


def _huber_loss(r: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


def _l2_norm(*arrs: np.ndarray) -> float:
    s = 0.0
    for a in arrs:
        s += float(np.sum(a * a))
    return float(np.sqrt(s))


def _frob_norm(xx: np.ndarray, yy: np.ndarray, xy: np.ndarray) -> float:
    return float(np.sqrt(np.sum(xx * xx + yy * yy + 2.0 * xy * xy)))


def _pad_inputs(
    y_obs: np.ndarray,
    m0: np.ndarray,
    gx_obs: np.ndarray,
    gy_obs: np.ndarray,
    mg: np.ndarray,
    pad: int,
):
    obs_vals = y_obs[m0 > 0.5]
    z_shift = float(np.median(obs_vals)) if obs_vals.size > 0 else 0.0
    y_c = np.where(m0 > 0.5, y_obs - z_shift, 0.0).astype(np.float64)
    gx_c = np.where(mg > 0.5, gx_obs, 0.0).astype(np.float64)
    gy_c = np.where(mg > 0.5, gy_obs, 0.0).astype(np.float64)

    y_p = np.pad(y_c, pad, mode="constant", constant_values=0.0)
    m0_p = np.pad(m0.astype(np.float64), pad, mode="constant", constant_values=0.0)
    gx_p = np.pad(gx_c, pad, mode="constant", constant_values=0.0)
    gy_p = np.pad(gy_c, pad, mode="constant", constant_values=0.0)
    mg_p = np.pad(mg.astype(np.float64), pad, mode="constant", constant_values=0.0)
    return z_shift, y_p, m0_p, gx_p, gy_p, mg_p


def _precompute_3x3_spectral_inv(H: int, W: int, cfg: SolverConfig):
    wx = 2.0 * np.pi * np.fft.rfftfreq(W)
    wy = 2.0 * np.pi * np.fft.fftfreq(H)
    WY, WX = np.meshgrid(wy, wx, indexing="ij")
    dx_hat = (np.exp(1j * WX) - 1.0) / cfg.dx
    dy_hat = (np.exp(1j * WY) - 1.0) / cfg.dx
    dx_c = np.conj(dx_hat)
    dy_c = np.conj(dy_hat)
    dx2 = (dx_hat * dx_c).real
    dy2 = (dy_hat * dy_c).real

    A = np.zeros((H, W // 2 + 1, 3, 3), dtype=np.complex128)
    A[..., 0, 0] = cfg.rho_d + cfg.rho_1 * (dx2 + dy2)
    A[..., 0, 1] = -cfg.rho_1 * dx_c
    A[..., 0, 2] = -cfg.rho_1 * dy_c
    A[..., 1, 0] = -cfg.rho_1 * dx_hat
    A[..., 1, 1] = cfg.rho_g + cfg.rho_1 + cfg.rho_0 * (dx2 + 0.5 * dy2)
    A[..., 1, 2] = 0.5 * cfg.rho_0 * dy_c * dx_hat
    A[..., 2, 0] = -cfg.rho_1 * dy_hat
    A[..., 2, 1] = 0.5 * cfg.rho_0 * dx_c * dy_hat
    A[..., 2, 2] = cfg.rho_g + cfg.rho_1 + cfg.rho_0 * (dy2 + 0.5 * dx2)

    A_inv = np.linalg.inv(A)
    return A_inv, dx_hat, dy_hat, dx_c, dy_c


def compute_tgv2_diagnostics(
    phi: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    u0: np.ndarray,
    ugx: np.ndarray,
    ugy: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    qxx: np.ndarray,
    qyy: np.ndarray,
    qxy: np.ndarray,
    u0_prev: np.ndarray,
    ugx_prev: np.ndarray,
    ugy_prev: np.ndarray,
    px_prev: np.ndarray,
    py_prev: np.ndarray,
    qxx_prev: np.ndarray,
    qyy_prev: np.ndarray,
    qxy_prev: np.ndarray,
    sl: Tuple[slice, slice],
    cfg: SolverConfig,
) -> Dict[str, float]:
    """Compute raw + per-group normalized ADMM residuals and inner-domain coupling gaps for TGV2."""
    gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
    exx, eyy, exy = sym_grad_fwd(vx, vy, cfg.dx)

    primal_sq = (
        (phi - u0) ** 2
        + (vx - ugx) ** 2
        + (vy - ugy) ** 2
        + (gphi_x - vx - px) ** 2
        + (gphi_y - vy - py) ** 2
        + (exx - qxx) ** 2
        + (eyy - qyy) ** 2
        + 2.0 * (exy - qxy) ** 2
    )
    aux_sq = (
        (cfg.rho_d * (u0 - u0_prev)) ** 2
        + (cfg.rho_g * (ugx - ugx_prev)) ** 2
        + (cfg.rho_g * (ugy - ugy_prev)) ** 2
        + (cfg.rho_1 * (px - px_prev)) ** 2
        + (cfg.rho_1 * (py - py_prev)) ** 2
        + (cfg.rho_0 * (qxx - qxx_prev)) ** 2
        + (cfg.rho_0 * (qyy - qyy_prev)) ** 2
        + 2.0 * (cfg.rho_0 * (qxy - qxy_prev)) ** 2
    )
    raw_primal = float(np.sqrt(np.mean(primal_sq)))
    raw_aux = float(np.sqrt(np.mean(aux_sq)))

    norm_u0 = _l2_norm(phi - u0) / max(1e-12, _l2_norm(phi), _l2_norm(u0))
    norm_ug = _l2_norm(vx - ugx, vy - ugy) / max(1e-12, _l2_norm(vx, vy), _l2_norm(ugx, ugy))
    norm_p = _l2_norm(gphi_x - vx - px, gphi_y - vy - py) / max(
        1e-12, _l2_norm(gphi_x - vx, gphi_y - vy), _l2_norm(px, py)
    )
    norm_q = _frob_norm(exx - qxx, eyy - qyy, exy - qxy) / max(
        1e-12, _frob_norm(exx, eyy, exy), _frob_norm(qxx, qyy, qxy)
    )
    norm_primal_max = float(max(norm_u0, norm_ug, norm_p, norm_q))

    aux_scale_sq = (
        (cfg.rho_d * u0) ** 2
        + (cfg.rho_g * ugx) ** 2
        + (cfg.rho_g * ugy) ** 2
        + (cfg.rho_1 * px) ** 2
        + (cfg.rho_1 * py) ** 2
        + (cfg.rho_0 * qxx) ** 2
        + (cfg.rho_0 * qyy) ** 2
        + 2.0 * (cfg.rho_0 * qxy) ** 2
    )
    norm_aux = float(np.sqrt(np.sum(aux_sq)) / max(1e-12, np.sqrt(np.sum(aux_scale_sq))))

    # Coupling gaps on unpadded inner domain
    gx_i, gy_i = gphi_x[sl], gphi_y[sl]
    vx_i, vy_i = vx[sl], vy[sl]
    exx_i, eyy_i, exy_i = exx[sl], eyy[sl], exy[sl]
    qxx_i, qyy_i, qxy_i = qxx[sl], qyy[sl], qxy[sl]

    dvx, dvy = vx_i - gx_i, vy_i - gy_i
    gap_v_rms = float(np.sqrt(np.mean(dvx * dvx + dvy * dvy)))
    gap_v_rel = float(_l2_norm(dvx, dvy) / max(1e-12, _l2_norm(gx_i, gy_i)))

    dqx, dqy, dqxy = exx_i - qxx_i, eyy_i - qyy_i, exy_i - qxy_i
    gap_q_rms = float(np.sqrt(np.mean(dqx * dqx + dqy * dqy + 2.0 * dqxy * dqxy)))
    gap_q_rel = float(_frob_norm(dqx, dqy, dqxy) / max(1e-12, _frob_norm(exx_i, eyy_i, exy_i)))

    return {
        "primal_res": raw_primal,
        "aux_change_proxy": raw_aux,
        "norm_res_u0": float(norm_u0),
        "norm_res_ug": float(norm_ug),
        "norm_res_p": float(norm_p),
        "norm_res_q": float(norm_q),
        "norm_primal_max": norm_primal_max,
        "norm_aux_proxy": norm_aux,
        "gap_v_gradphi_rms": gap_v_rms,
        "gap_v_gradphi_rel": gap_v_rel,
        "gap_q_Ev_rms": gap_q_rms,
        "gap_q_Ev_rel": gap_q_rel,
    }


def compute_tv1_diagnostics(
    phi: np.ndarray,
    u0: np.ndarray,
    ugx: np.ndarray,
    ugy: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    u0_prev: np.ndarray,
    ugx_prev: np.ndarray,
    ugy_prev: np.ndarray,
    px_prev: np.ndarray,
    py_prev: np.ndarray,
    cfg: SolverConfig,
) -> Dict[str, float]:
    """Compute raw + per-group normalized ADMM residuals for Hermite-TV1."""
    gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
    primal_sq = (
        (phi - u0) ** 2
        + (gphi_x - ugx) ** 2
        + (gphi_y - ugy) ** 2
        + (gphi_x - px) ** 2
        + (gphi_y - py) ** 2
    )
    aux_sq = (
        (cfg.rho_d * (u0 - u0_prev)) ** 2
        + (cfg.rho_g * (ugx - ugx_prev)) ** 2
        + (cfg.rho_g * (ugy - ugy_prev)) ** 2
        + (cfg.rho_1 * (px - px_prev)) ** 2
        + (cfg.rho_1 * (py - py_prev)) ** 2
    )
    raw_primal = float(np.sqrt(np.mean(primal_sq)))
    raw_aux = float(np.sqrt(np.mean(aux_sq)))

    norm_u0 = _l2_norm(phi - u0) / max(1e-12, _l2_norm(phi), _l2_norm(u0))
    norm_ug = _l2_norm(gphi_x - ugx, gphi_y - ugy) / max(1e-12, _l2_norm(gphi_x, gphi_y), _l2_norm(ugx, ugy))
    norm_p = _l2_norm(gphi_x - px, gphi_y - py) / max(1e-12, _l2_norm(gphi_x, gphi_y), _l2_norm(px, py))
    norm_primal_max = float(max(norm_u0, norm_ug, norm_p))

    aux_scale_sq = (
        (cfg.rho_d * u0) ** 2
        + (cfg.rho_g * ugx) ** 2
        + (cfg.rho_g * ugy) ** 2
        + (cfg.rho_1 * px) ** 2
        + (cfg.rho_1 * py) ** 2
    )
    norm_aux = float(np.sqrt(np.sum(aux_sq)) / max(1e-12, np.sqrt(np.sum(aux_scale_sq))))

    return {
        "primal_res": raw_primal,
        "aux_change_proxy": raw_aux,
        "norm_res_u0": float(norm_u0),
        "norm_res_ug": float(norm_ug),
        "norm_res_p": float(norm_p),
        "norm_res_q": float("nan"),
        "norm_primal_max": norm_primal_max,
        "norm_aux_proxy": norm_aux,
        "gap_v_gradphi_rms": float("nan"),
        "gap_v_gradphi_rel": float("nan"),
        "gap_q_Ev_rms": float("nan"),
        "gap_q_Ev_rel": float("nan"),
    }


def _tgv2_true_objective(
    phi: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    y_p: np.ndarray,
    m0_p: np.ndarray,
    gx_p: np.ndarray,
    gy_p: np.ndarray,
    mg_p: np.ndarray,
    hv: bool,
    hg: bool,
    cfg: SolverConfig,
    alpha0_weight: Optional[np.ndarray] = None,
) -> float:
    r0 = np.abs(phi - y_p)
    rg = np.hypot(vx - gx_p, vy - gy_p)
    d0 = float(np.sum(m0_p * _huber_loss(r0, cfg.huber_d0))) if hv else float(0.5 * np.sum(m0_p * r0 * r0))
    dg = float(cfg.lam_g * np.sum(mg_p * _huber_loss(rg, cfg.huber_dg))) if hg else float(0.5 * cfg.lam_g * np.sum(mg_p * rg * rg))
    gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
    exx, eyy, exy = sym_grad_fwd(vx, vy, cfg.dx)
    q_frob = np.sqrt(exx * exx + eyy * eyy + 2.0 * exy * exy)
    # v1.5: alpha0_weight is either scalar-equivalent None or a padded nonnegative HxW map.
    alpha_q = cfg.alpha0 if alpha0_weight is None else alpha0_weight
    reg = float(
        cfg.alpha1 * np.sum(np.hypot(gphi_x - vx, gphi_y - vy))
        + np.sum(alpha_q * q_frob)
    )
    return d0 + dg + reg


def _tv1_true_objective(
    phi: np.ndarray,
    y_p: np.ndarray,
    m0_p: np.ndarray,
    gx_p: np.ndarray,
    gy_p: np.ndarray,
    mg_p: np.ndarray,
    hv: bool,
    hg: bool,
    cfg: SolverConfig,
) -> float:
    gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
    r0 = np.abs(phi - y_p)
    rg = np.hypot(gphi_x - gx_p, gphi_y - gy_p)
    d0 = float(np.sum(m0_p * _huber_loss(r0, cfg.huber_d0))) if hv else float(0.5 * np.sum(m0_p * r0 * r0))
    dg = float(cfg.lam_g * np.sum(mg_p * _huber_loss(rg, cfg.huber_dg))) if hg else float(0.5 * cfg.lam_g * np.sum(mg_p * rg * rg))
    reg = float(cfg.alpha1 * np.sum(np.hypot(gphi_x, gphi_y)))
    return d0 + dg + reg


def solve_hermite_tgv2_2d(
    y_obs: np.ndarray,
    m0: np.ndarray,
    gx_obs: np.ndarray,
    gy_obs: np.ndarray,
    mg: np.ndarray,
    cfg: Optional[SolverConfig] = None,
    init_phi: Optional[np.ndarray] = None,
    init_vx: Optional[np.ndarray] = None,
    init_vy: Optional[np.ndarray] = None,
    alpha0_map: Optional[np.ndarray] = None,
) -> Dict:
    """Solve Hermite-TGV2 with optional pixelwise nonnegative alpha0(distance) map.

    When ``alpha0_map is None`` this is the sealed scalar-alpha0 solver.  A supplied map has
    the unpadded inner shape and is edge-padded to the FFT/ADMM domain.  It changes only the
    q-prox threshold and true-objective q term; the 3x3 Fourier matrix remains rho-only.
    """
    t0 = time.perf_counter()
    cfg = cfg or SolverConfig()
    hv, hg = cfg.resolve_huber_flags()
    any_huber = hv or hg
    _, iter_plan = _validate_and_split_budget(cfg.admm_iters, cfg.irls_rounds, any_huber)

    H0, W0 = y_obs.shape
    pad = int(cfg.pad)
    sl = (slice(pad, pad + H0), slice(pad, pad + W0))

    z_shift, y_p, m0_p, gx_p, gy_p, mg_p = _pad_inputs(y_obs, m0, gx_obs, gy_obs, mg, pad)
    H, W = y_p.shape
    A_inv, _, _, dx_c, dy_c = _precompute_3x3_spectral_inv(H, W, cfg)

    if alpha0_map is not None:
        alpha0_inner = np.asarray(alpha0_map, dtype=np.float64)
        if alpha0_inner.shape != (H0, W0):
            raise ValueError(
                f"alpha0_map shape {alpha0_inner.shape} must match observation grid {(H0, W0)}."
            )
        if not np.all(np.isfinite(alpha0_inner)) or np.any(alpha0_inner < 0.0):
            raise ValueError("alpha0_map must contain only finite nonnegative values.")
        alpha0_weight_p = np.pad(alpha0_inner, pad, mode="edge")
    else:
        alpha0_inner = None
        alpha0_weight_p = None

    if init_phi is not None:
        phi = np.pad((init_phi - z_shift).astype(np.float64), pad, mode="edge")
    else:
        phi = np.zeros((H, W), dtype=np.float64)
    if init_vx is not None and init_vy is not None:
        vx = np.pad(init_vx.astype(np.float64), pad, mode="edge")
        vy = np.pad(init_vy.astype(np.float64), pad, mode="edge")
    else:
        vx = np.zeros((H, W), dtype=np.float64)
        vy = np.zeros((H, W), dtype=np.float64)

    u0 = phi.copy()
    ugx = vx.copy()
    ugy = vy.copy()
    px, py = grad_fwd(phi, cfg.dx)
    px -= vx
    py -= vy
    qxx, qyy, qxy = sym_grad_fwd(vx, vy, cfg.dx)

    du0 = np.zeros_like(phi)
    dugx = np.zeros_like(vx)
    dugy = np.zeros_like(vy)
    dpx = np.zeros_like(px)
    dpy = np.zeros_like(py)
    dqxx = np.zeros_like(qxx)
    dqyy = np.zeros_like(qyy)
    dqxy = np.zeros_like(qxy)

    w0 = m0_p.copy()
    wg = mg_p.copy()
    if init_phi is not None:
        if hv:
            w0 = m0_p * (cfg.huber_d0 / np.maximum(cfg.huber_d0, np.abs(phi - y_p)))
        if hg:
            wg = mg_p * (cfg.huber_dg / np.maximum(cfg.huber_dg, np.hypot(vx - gx_p, vy - gy_p)))

    tau_p = cfg.alpha1 / cfg.rho_1
    tau_q = cfg.alpha0 / cfg.rho_0 if alpha0_weight_p is None else alpha0_weight_p / cfg.rho_0
    diag: List[Dict[str, float]] = []
    total_executed = 0

    for r, n_it in enumerate(iter_plan):
        denom0 = w0 + cfg.rho_d
        denom_g = cfg.lam_g * wg + cfg.rho_g
        wy0 = w0 * y_p
        wgx = cfg.lam_g * wg * gx_p
        wgy = cfg.lam_g * wg * gy_p

        # For single-round L2 runs, also log intermediate checkpoints at 1/3, 2/3, and final
        if not any_huber and n_it >= 6:
            ckpt_iters = sorted(set([n_it // 3, (2 * n_it) // 3, n_it]))
        else:
            ckpt_iters = [n_it]

        last_d: Dict[str, float] = {}
        for it_local in range(1, n_it + 1):
            u0_prev, ugx_prev, ugy_prev = u0.copy(), ugx.copy(), ugy.copy()
            px_prev, py_prev = px.copy(), py.copy()
            qxx_prev, qyy_prev, qxy_prev = qxx.copy(), qyy.copy(), qxy.copy()

            u0 = (wy0 + cfg.rho_d * (phi + du0)) / denom0
            ugx = (wgx + cfg.rho_g * (vx + dugx)) / denom_g
            ugy = (wgy + cfg.rho_g * (vy + dugy)) / denom_g

            gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
            tx = gphi_x - vx + dpx
            ty = gphi_y - vy + dpy
            tn = np.hypot(tx, ty)
            sc_p = np.maximum(0.0, 1.0 - tau_p / np.maximum(tn, 1e-12))
            px, py = tx * sc_p, ty * sc_p

            exx, eyy, exy = sym_grad_fwd(vx, vy, cfg.dx)
            sxx, syy, sxy = exx + dqxx, eyy + dqyy, exy + dqxy
            sn = np.sqrt(sxx * sxx + syy * syy + 2.0 * sxy * sxy)
            sc_q = np.maximum(0.0, 1.0 - tau_q / np.maximum(sn, 1e-12))
            qxx, qyy, qxy = sxx * sc_q, syy * sc_q, sxy * sc_q

            b0 = cfg.rho_d * np.fft.rfft2(u0 - du0) + cfg.rho_1 * (
                dx_c * np.fft.rfft2(px - dpx) + dy_c * np.fft.rfft2(py - dpy)
            )
            b1 = (
                cfg.rho_g * np.fft.rfft2(ugx - dugx)
                - cfg.rho_1 * np.fft.rfft2(px - dpx)
                + cfg.rho_0 * (dx_c * np.fft.rfft2(qxx - dqxx) + dy_c * np.fft.rfft2(qxy - dqxy))
            )
            b2 = (
                cfg.rho_g * np.fft.rfft2(ugy - dugy)
                - cfg.rho_1 * np.fft.rfft2(py - dpy)
                + cfg.rho_0 * (dy_c * np.fft.rfft2(qyy - dqyy) + dx_c * np.fft.rfft2(qxy - dqxy))
            )

            phi = np.fft.irfft2(A_inv[..., 0, 0] * b0 + A_inv[..., 0, 1] * b1 + A_inv[..., 0, 2] * b2, s=(H, W))
            vx = np.fft.irfft2(A_inv[..., 1, 0] * b0 + A_inv[..., 1, 1] * b1 + A_inv[..., 1, 2] * b2, s=(H, W))
            vy = np.fft.irfft2(A_inv[..., 2, 0] * b0 + A_inv[..., 2, 1] * b1 + A_inv[..., 2, 2] * b2, s=(H, W))

            du0 += phi - u0
            dugx += vx - ugx
            dugy += vy - ugy
            gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
            dpx += (gphi_x - vx) - px
            dpy += (gphi_y - vy) - py
            exx, eyy, exy = sym_grad_fwd(vx, vy, cfg.dx)
            dqxx += exx - qxx
            dqyy += eyy - qyy
            dqxy += exy - qxy

            total_executed += 1
            if it_local in ckpt_iters:
                last_d = compute_tgv2_diagnostics(
                    phi, vx, vy, u0, ugx, ugy, px, py, qxx, qyy, qxy,
                    u0_prev, ugx_prev, ugy_prev, px_prev, py_prev, qxx_prev, qyy_prev, qxy_prev,
                    sl, cfg,
                )
                obj_val = _tgv2_true_objective(
                    phi, vx, vy, y_p, m0_p, gx_p, gy_p, mg_p, hv, hg, cfg,
                    alpha0_weight=alpha0_weight_p,
                )
                row = {
                    "round": r + 1,
                    "cum_iters": total_executed,
                    "obj": obj_val,
                }
                row.update(last_d)
                diag.append(row)

        # Recompute IRLS weights at end of each round (including final round for audit)
        if hv:
            w0 = m0_p * (cfg.huber_d0 / np.maximum(cfg.huber_d0, np.abs(phi - y_p)))
        else:
            w0 = m0_p.copy()
        if hg:
            wg = mg_p * (cfg.huber_dg / np.maximum(cfg.huber_dg, np.hypot(vx - gx_p, vy - gy_p)))
        else:
            wg = mg_p.copy()

    phi_out = phi[sl] + z_shift
    vx_out = vx[sl]
    vy_out = vy[sl]
    w0_out = w0[sl]
    wg_out = wg[sl]

    obj_rel_change = (
        abs(diag[-1]["obj"] - diag[-2]["obj"]) / max(1e-12, abs(diag[-2]["obj"]))
        if len(diag) >= 2
        else float("nan")
    )

    last = diag[-1]
    return {
        "phi": phi_out.astype(np.float32),
        "vx": vx_out.astype(np.float32),
        "vy": vy_out.astype(np.float32),
        "w0": w0_out.astype(np.float32),
        "wg": wg_out.astype(np.float32),
        "alpha0_map": alpha0_inner.astype(np.float32) if alpha0_inner is not None else np.full((H0, W0), cfg.alpha0, dtype=np.float32),
        "diag": diag,
        "total_iters_executed": total_executed,
        "final_primal_res": last["primal_res"],
        "final_aux_change_proxy": last["aux_change_proxy"],
        "final_norm_res_u0": last["norm_res_u0"],
        "final_norm_res_ug": last["norm_res_ug"],
        "final_norm_res_p": last["norm_res_p"],
        "final_norm_res_q": last["norm_res_q"],
        "final_norm_primal_max": last["norm_primal_max"],
        "final_norm_aux_proxy": last["norm_aux_proxy"],
        "final_gap_v_gradphi_rms": last["gap_v_gradphi_rms"],
        "final_gap_v_gradphi_rel": last["gap_v_gradphi_rel"],
        "final_gap_q_Ev_rms": last["gap_q_Ev_rms"],
        "final_gap_q_Ev_rel": last["gap_q_Ev_rel"],
        "final_obj": last["obj"],
        "obj_rel_change": float(obj_rel_change),
        "runtime_s": float(time.perf_counter() - t0),
    }


def solve_hermite_tv1_2d(
    y_obs: np.ndarray,
    m0: np.ndarray,
    gx_obs: np.ndarray,
    gy_obs: np.ndarray,
    mg: np.ndarray,
    cfg: Optional[SolverConfig] = None,
    init_phi: Optional[np.ndarray] = None,
) -> Dict:
    """1st-order Hermite-TV1 solver supporting L2, Joint Huber, ValHuber, and GradHuber."""
    t0 = time.perf_counter()
    cfg = cfg or SolverConfig()
    hv, hg = cfg.resolve_huber_flags()
    any_huber = hv or hg
    _, iter_plan = _validate_and_split_budget(cfg.admm_iters, cfg.irls_rounds, any_huber)

    H0, W0 = y_obs.shape
    pad = int(cfg.pad)
    sl = (slice(pad, pad + H0), slice(pad, pad + W0))

    z_shift, y_p, m0_p, gx_p, gy_p, mg_p = _pad_inputs(y_obs, m0, gx_obs, gy_obs, mg, pad)
    H, W = y_p.shape

    wx = 2.0 * np.pi * np.fft.rfftfreq(W)
    wy = 2.0 * np.pi * np.fft.fftfreq(H)
    WY, WX = np.meshgrid(wy, wx, indexing="ij")
    dx_hat = (np.exp(1j * WX) - 1.0) / cfg.dx
    dy_hat = (np.exp(1j * WY) - 1.0) / cfg.dx
    dx_c, dy_c = np.conj(dx_hat), np.conj(dy_hat)
    lap = (dx_hat * dx_c + dy_hat * dy_c).real

    denom_fft = cfg.rho_d + (cfg.rho_g + cfg.rho_1) * lap
    tau_p = cfg.alpha1 / cfg.rho_1

    if init_phi is not None:
        phi = np.pad((init_phi - z_shift).astype(np.float64), pad, mode="edge")
    else:
        phi = np.zeros((H, W), dtype=np.float64)

    u0 = phi.copy()
    ugx, ugy = grad_fwd(phi, cfg.dx)
    px, py = ugx.copy(), ugy.copy()
    du0 = np.zeros_like(phi)
    dugx, dugy = np.zeros_like(phi), np.zeros_like(phi)
    dpx, dpy = np.zeros_like(phi), np.zeros_like(phi)

    w0 = m0_p.copy()
    wg = mg_p.copy()
    if init_phi is not None:
        if hv:
            w0 = m0_p * (cfg.huber_d0 / np.maximum(cfg.huber_d0, np.abs(phi - y_p)))
        if hg:
            wg = mg_p * (cfg.huber_dg / np.maximum(cfg.huber_dg, np.hypot(ugx - gx_p, ugy - gy_p)))

    diag: List[Dict[str, float]] = []
    total_executed = 0

    for r, n_it in enumerate(iter_plan):
        denom0 = w0 + cfg.rho_d
        denom_g = cfg.lam_g * wg + cfg.rho_g
        wy0 = w0 * y_p
        wgx = cfg.lam_g * wg * gx_p
        wgy = cfg.lam_g * wg * gy_p

        if not any_huber and n_it >= 6:
            ckpt_iters = sorted(set([n_it // 3, (2 * n_it) // 3, n_it]))
        else:
            ckpt_iters = [n_it]

        for it_local in range(1, n_it + 1):
            u0_prev, ugx_prev, ugy_prev = u0.copy(), ugx.copy(), ugy.copy()
            px_prev, py_prev = px.copy(), py.copy()

            u0 = (wy0 + cfg.rho_d * (phi + du0)) / denom0
            gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
            ugx = (wgx + cfg.rho_g * (gphi_x + dugx)) / denom_g
            ugy = (wgy + cfg.rho_g * (gphi_y + dugy)) / denom_g

            tx, ty = gphi_x + dpx, gphi_y + dpy
            tn = np.hypot(tx, ty)
            sc = np.maximum(0.0, 1.0 - tau_p / np.maximum(tn, 1e-12))
            px, py = tx * sc, ty * sc

            rhs = (
                cfg.rho_d * np.fft.rfft2(u0 - du0)
                + cfg.rho_g * (dx_c * np.fft.rfft2(ugx - dugx) + dy_c * np.fft.rfft2(ugy - dugy))
                + cfg.rho_1 * (dx_c * np.fft.rfft2(px - dpx) + dy_c * np.fft.rfft2(py - dpy))
            )
            phi = np.fft.irfft2(rhs / denom_fft, s=(H, W))

            du0 += phi - u0
            gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
            dugx += gphi_x - ugx
            dugy += gphi_y - ugy
            dpx += gphi_x - px
            dpy += gphi_y - py

            total_executed += 1
            if it_local in ckpt_iters:
                last_d = compute_tv1_diagnostics(
                    phi, u0, ugx, ugy, px, py,
                    u0_prev, ugx_prev, ugy_prev, px_prev, py_prev,
                    cfg,
                )
                obj_val = _tv1_true_objective(phi, y_p, m0_p, gx_p, gy_p, mg_p, hv, hg, cfg)
                row = {
                    "round": r + 1,
                    "cum_iters": total_executed,
                    "obj": obj_val,
                }
                row.update(last_d)
                diag.append(row)

        gphi_x, gphi_y = grad_fwd(phi, cfg.dx)
        if hv:
            w0 = m0_p * (cfg.huber_d0 / np.maximum(cfg.huber_d0, np.abs(phi - y_p)))
        else:
            w0 = m0_p.copy()
        if hg:
            wg = mg_p * (cfg.huber_dg / np.maximum(cfg.huber_dg, np.hypot(gphi_x - gx_p, gphi_y - gy_p)))
        else:
            wg = mg_p.copy()

    phi_out = phi[sl] + z_shift
    vx_out, vy_out = grad_fwd(phi_out, cfg.dx)
    obj_rel_change = (
        abs(diag[-1]["obj"] - diag[-2]["obj"]) / max(1e-12, abs(diag[-2]["obj"]))
        if len(diag) >= 2
        else float("nan")
    )
    last = diag[-1]
    return {
        "phi": phi_out.astype(np.float32),
        "vx": vx_out.astype(np.float32),
        "vy": vy_out.astype(np.float32),
        "w0": w0[sl].astype(np.float32),
        "wg": wg[sl].astype(np.float32),
        "diag": diag,
        "total_iters_executed": total_executed,
        "final_primal_res": last["primal_res"],
        "final_aux_change_proxy": last["aux_change_proxy"],
        "final_norm_res_u0": last["norm_res_u0"],
        "final_norm_res_ug": last["norm_res_ug"],
        "final_norm_res_p": last["norm_res_p"],
        "final_norm_res_q": last["norm_res_q"],
        "final_norm_primal_max": last["norm_primal_max"],
        "final_norm_aux_proxy": last["norm_aux_proxy"],
        "final_gap_v_gradphi_rms": last["gap_v_gradphi_rms"],
        "final_gap_v_gradphi_rel": last["gap_v_gradphi_rel"],
        "final_gap_q_Ev_rms": last["gap_q_Ev_rms"],
        "final_gap_q_Ev_rel": last["gap_q_Ev_rel"],
        "final_obj": last["obj"],
        "obj_rel_change": float(obj_rel_change),
        "runtime_s": float(time.perf_counter() - t0),
    }
