from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from SimpleWorld import World


@dataclass
class TrafficAgent:
    id: Any
    state: np.ndarray              # [x, y, vx, vy] at Last_Update
    Last_Update: float = 0.0       # Timestamp t0 of latest ADS-B snapshot [s]
    Sigma_p: float = 10.7          # Initial position std [ft]
    Sigma_v: float = 3.28          # Initial velocity std [ft/s]
    Sigma_a: float = 7.5           # DWNA unmodeled acceleration std [ft/s^2]
    radius: float = 5.0            # Physical intruder radius [ft]

    def __post_init__(self) -> None:
        self.state = np.asarray(self.state, dtype=np.float64).reshape(4).copy()
        self.H: np.ndarray = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.Covariance: np.ndarray = np.diag(
            [self.Sigma_p**2, self.Sigma_p**2, self.Sigma_v**2, self.Sigma_v**2]
        )

    def Predict(self, time: float, dt: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Recursive discrete-time constant-velocity + DWNA prediction from Last_Update to `time`.
        Returns (mu_pos_2, sigma_pos_2x2). Primarily used for plotting and verification.
        """
        tau = max(0.0, float(time) - float(self.Last_Update))
        mu = self.state.copy()
        cov = self.Covariance.copy()

        if tau <= 1e-12:
            return self.H @ mu, self.H @ cov @ self.H.T

        n_full = int(math.floor(tau / dt))
        rem = tau - n_full * dt

        if n_full > 0:
            F = np.array(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            q_scale = self.Sigma_a**2
            Q = q_scale * np.array(
                [
                    [(dt**4) / 4.0, 0.0, (dt**3) / 2.0, 0.0],
                    [0.0, (dt**4) / 4.0, 0.0, (dt**3) / 2.0],
                    [(dt**3) / 2.0, 0.0, dt**2, 0.0],
                    [0.0, (dt**3) / 2.0, 0.0, dt**2],
                ],
                dtype=np.float64,
            )
            FT = F.T
            for _ in range(n_full):
                mu = F @ mu
                cov = F @ cov @ FT + Q

        if rem > 1e-12:
            F_r = np.array(
                [
                    [1.0, 0.0, rem, 0.0],
                    [0.0, 1.0, 0.0, rem],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            q_scale = self.Sigma_a**2
            Q_r = q_scale * np.array(
                [
                    [(rem**4) / 4.0, 0.0, (rem**3) / 2.0, 0.0],
                    [0.0, (rem**4) / 4.0, 0.0, (rem**3) / 2.0],
                    [(rem**3) / 2.0, 0.0, rem**2, 0.0],
                    [0.0, (rem**3) / 2.0, 0.0, rem**2],
                ],
                dtype=np.float64,
            )
            mu = F_r @ mu
            cov = F_r @ cov @ F_r.T + Q_r

        return self.H @ mu, self.H @ cov @ self.H.T


def _unpack_traffic(traf: Any) -> Tuple[float, float, float, float, float, float, float, float]:
    """
    Normalizes either `Risk_Eval.TrafficAgent` or `HeadlessRunner.TrafficBeliefSnapshot`
    into (x0, y0, vx0, vy0, t0, sigma_p, sigma_v, sigma_a).
    """
    if hasattr(traf, "state"):
        st = np.asarray(traf.state, dtype=np.float64)
        x0, y0, vx0, vy0 = float(st[0]), float(st[1]), float(st[2]), float(st[3])
        t0 = float(getattr(traf, "Last_Update", 0.0))
        sp = float(getattr(traf, "Sigma_p", 10.7))
        sv = float(getattr(traf, "Sigma_v", 3.28))
        sa = float(getattr(traf, "Sigma_a", 7.5))
    else:
        pos = np.asarray(traf.position, dtype=np.float64)
        vel = np.asarray(traf.velocity, dtype=np.float64)
        x0, y0, vx0, vy0 = float(pos[0]), float(pos[1]), float(vel[0]), float(vel[1])
        t0 = float(getattr(traf, "t0", 0.0))
        sp = float(getattr(traf, "sigma_p", 10.7))
        sv = float(getattr(traf, "sigma_v", 3.28))
        sa = float(getattr(traf, "sigma_a", 7.5))
    return x0, y0, vx0, vy0, t0, sp, sv, sa


@dataclass
class RiskEvaluation:
    world: World
    resolution: float = 1.0
    static_dclear: float = 100.0
    traf_min_sep: float = 50.0           # Hard physical separation radius d_min [ft]
    p_hard: float = 0.95                 # Hard rejection confidence (gamma_hard = 5.9915)
    p_gate: float = 0.999                # Outer soft-risk cutoff (gamma_gate = 13.8155)
    max_traffic_horizon: float = 15.0    # Finite prediction horizon H_traf [s]
    predict_dt: float = 0.1              # Discrete DWNA step dt_p [s]
    deterministic_traffic: bool = False  # True = CV hard d_min disk only (primary baseline)

    def __post_init__(self) -> None:
        self.gamma_hard: float = -2.0 * math.log(max(1e-12, 1.0 - self.p_hard))
        self.gamma_gate: float = -2.0 * math.log(max(1e-12, 1.0 - self.p_gate))
        self._sqrt_gamma_hard: float = math.sqrt(self.gamma_hard)

    def evaluate_StaticRisk(self, point: np.ndarray) -> float:
        risk = 0.0
        if not self.world.Obstacles:
            return 0.0
        for obs in self.world.Obstacles:
            dis = obs.distance(point=point)
            if dis < self.static_dclear:
                risk = max(risk, (self.static_dclear - dis) / self.static_dclear)
        return float(risk)

    def evaluate_traffic_risk_batch(
        self,
        pts: np.ndarray,
        times: np.ndarray,
        traffic_list: Optional[List[Any]] = None,
    ) -> Tuple[bool, np.ndarray]:
        """
        Vectorized 3-tier Mahalanobis traffic risk over M query states (pts: Mx2, times: M).
        Returns (hard_breach, risks_M) where risks_M is in [0.0, 1.0] if hard_breach is False.
        """
        m_pts = len(pts)
        risks = np.zeros(m_pts, dtype=np.float64)
        tlist = self.world.Traffic if traffic_list is None else traffic_list

        if m_pts == 0 or not tlist:
            return False, risks

        px = pts[:, 0]
        py = pts[:, 1]
        d_min = float(self.traf_min_sep)
        d_min_sq = d_min * d_min
        dt_p = float(self.predict_dt)
        h_max = float(self.max_traffic_horizon)

        for traf in tlist:
            x0, y0, vx0, vy0, t0, sp, sv, sa = _unpack_traffic(traf)
            tau = times - t0

            # Only evaluate samples inside the active prediction horizon [0, H_traf]
            active = (tau >= -1e-9) & (tau <= h_max + 1e-9)
            if not np.any(active):
                continue

            tau_a = np.maximum(tau[active], 0.0)
            dx = px[active] - (x0 + vx0 * tau_a)
            dy = py[active] - (y0 + vy0 * tau_a)
            dist_sq = dx * dx + dy * dy

            # Primary baseline mode: deterministic constant-velocity hard disk only
            if self.deterministic_traffic:
                if np.any(dist_sq <= d_min_sq):
                    return True, np.full(m_pts, np.inf, dtype=np.float64)
                continue

            # Exact closed-form multi-step isotropic DWNA position variance
            sa2 = sa * sa
            proc_var = np.where(
                tau_a <= dt_p,
                sa2 * (tau_a**4) * 0.25,
                sa2 * ((dt_p * (tau_a**3)) / 3.0 - ((dt_p**3) * tau_a) / 12.0),
            )
            base_var = (sp * sp) + (sv * sv) * (tau_a * tau_a) + proc_var

            # Trace-minimizing ellipsoidal outer bound of gamma_hard ellipse + d_min disc
            # Algebraically exact for isotropic Sigma_p: sqrt(gamma_hard * sigma_tilde^2) = sqrt(gamma_hard)*sigma + d_min
            sigma_aug_sq = ((self._sqrt_gamma_hard * np.sqrt(base_var) + d_min) ** 2) / self.gamma_hard
            d_m_sq = dist_sq / np.maximum(sigma_aug_sq, 1e-12)

            # Tier 1: Hard chance-constraint rejection
            if np.any(d_m_sq <= self.gamma_hard):
                return True, np.full(m_pts, np.inf, dtype=np.float64)

            # Tier 2 & 3: Normalized decaying exponential in (gamma_hard, gamma_gate), 0 beyond gamma_gate
            in_band = d_m_sq < self.gamma_gate
            if np.any(in_band):
                idx_active = np.flatnonzero(active)
                idx_band = idx_active[in_band]
                r_band = np.exp(-0.5 * (d_m_sq[in_band] - self.gamma_hard))
                risks[idx_band] = np.maximum(risks[idx_band], r_band)

        return False, risks

    def Traffic_Risk(self, point: np.ndarray, time: float, dt: float = 0.1) -> float:
        """Scalar convenience wrapper around `evaluate_traffic_risk_batch`."""
        pts = np.asarray(point[:2], dtype=np.float64).reshape(1, 2)
        times = np.array([float(time)], dtype=np.float64)
        hard_breach, risks = self.evaluate_traffic_risk_batch(pts, times)
        return float("inf") if hard_breach else float(risks[0])


# ---------------------------------------------------------------------------
# HeadlessRunner Adapters
# ---------------------------------------------------------------------------

def make_belief_builder(
    sigma_p: float = 10.7,
    sigma_v: float = 3.28,
    sigma_a: float = 7.5,
) -> Callable[[Any, np.ndarray, np.ndarray, float], TrafficAgent]:
    """Builds `Risk_Eval.TrafficAgent` snapshots for `HeadlessRunner.DynamicSimConfig`."""
    def _builder(intr: Any, pos_meas: np.ndarray, vel_meas: np.ndarray, t_now: float) -> TrafficAgent:
        return TrafficAgent(
            id=intr.id,
            state=np.array([pos_meas[0], pos_meas[1], vel_meas[0], vel_meas[1]], dtype=np.float64),
            Last_Update=float(t_now),
            Sigma_p=sigma_p,
            Sigma_v=sigma_v,
            Sigma_a=sigma_a,
            radius=float(getattr(intr, "radius", 5.0)),
        )
    return _builder


def make_traffic_risk_monitor(
    world: World,
    traf_min_sep: float = 50.0,
    p_hard: float = 0.95,
    p_gate: float = 0.999,
    max_traffic_horizon: float = 15.0,
    predict_dt: float = 0.1,
    deterministic_traffic: bool = False,
) -> Callable[[np.ndarray, np.ndarray, List[Any]], Tuple[bool, float]]:
    """
    Returns a `risk_monitor_fn(pts, times, beliefs)` for `HeadlessRunner.DynamicSimConfig`.
    Monitors dynamic traffic risk exclusively so residual static clutter cannot cause
    spurious mid-flight replans when no traffic is nearby.
    """
    evaluator = RiskEvaluation(
        world=world,
        traf_min_sep=traf_min_sep,
        p_hard=p_hard,
        p_gate=p_gate,
        max_traffic_horizon=max_traffic_horizon,
        predict_dt=predict_dt,
        deterministic_traffic=deterministic_traffic,
    )

    def _monitor(pts: np.ndarray, times: np.ndarray, beliefs: List[Any]) -> Tuple[bool, float]:
        if len(pts) == 0 or not beliefs:
            return False, 0.0

        hard_breach, risks = evaluator.evaluate_traffic_risk_batch(pts, times, traffic_list=beliefs)
        if hard_breach:
            return True, float("inf")

        if len(times) > 1:
            seg_dt = np.maximum(np.diff(times), 0.0)
            total_t = float(np.sum(seg_dt))
            if total_t > 1e-9:
                seg_r = 0.5 * (risks[:-1] + risks[1:])
                return False, float(np.sum(seg_r * seg_dt) / total_t)

        return False, float(np.mean(risks))

    return _monitor