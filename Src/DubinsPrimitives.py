"""
Closed-form 2D Dubins shortest-path primitives (Shkel & Lumelsky, 2001).

Coordinate convention (matches Agent.DubinsAgent and SimpleWorld):
  - 2D East-North Cartesian plane (x, y) in feet [ft]
  - Heading psi in [-pi, pi) measured counter-clockwise from +x (East) [rad]
  - Left turn (L):  +1 / r_min curvature (counter-clockwise, +omega)
  - Straight  (S):   0 curvature
  - Right turn (R): -1 / r_min curvature (clockwise, -omega)

Automatically JIT-compiles hot loops with Numba when installed, and falls back
cleanly to pure Python/NumPy otherwise.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def _decorator(fn):
            return fn
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return _decorator


# Canonical Dubins word IDs
WORD_LSL = 0
WORD_RSR = 1
WORD_LSR = 2
WORD_RSL = 3
WORD_RLR = 4
WORD_LRL = 5

WORD_NAMES = ("LSL", "RSR", "LSR", "RSL", "RLR", "LRL")

# Segment maneuver types: +1 = Left (CCW), 0 = Straight, -1 = Right (CW)
SEG_L = 1
SEG_S = 0
SEG_R = -1

_WORD_SEGMENTS = np.array(
    [
        [SEG_L, SEG_S, SEG_L],  # 0: LSL
        [SEG_R, SEG_S, SEG_R],  # 1: RSR
        [SEG_L, SEG_S, SEG_R],  # 2: LSR
        [SEG_R, SEG_S, SEG_L],  # 3: RSL
        [SEG_R, SEG_L, SEG_R],  # 4: RLR
        [SEG_L, SEG_R, SEG_L],  # 5: LRL
    ],
    dtype=np.int8,
)

_TWO_PI = 2.0 * math.pi
_INF = 1.0e30


@njit(cache=True)
def mod2pi(theta: float) -> float:
    """Wraps an angle into [0, 2*pi)."""
    res = theta - _TWO_PI * math.floor(theta / _TWO_PI)
    if res >= _TWO_PI:
        res -= _TWO_PI
    if res < 0.0:
        res += _TWO_PI
    return res


@njit(cache=True)
def wrap_pi(theta: float) -> float:
    """Wraps an angle into [-pi, pi)."""
    return (theta + math.pi) % _TWO_PI - math.pi


@njit(cache=True)
def _advance_segment(
    x: float,
    y: float,
    psi: float,
    seg_type: int,
    seg_len_norm: float,
    r_min: float,
) -> Tuple[float, float, float]:
    """Propagates a pose along one elementary Dubins segment of normalized length `seg_len_norm`."""
    if seg_len_norm <= 0.0:
        return x, y, psi

    if seg_type == SEG_S:
        dist = seg_len_norm * r_min
        return x + dist * math.cos(psi), y + dist * math.sin(psi), psi

    if seg_type == SEG_L:
        psi_next = psi + seg_len_norm
        x_next = x + r_min * (math.sin(psi_next) - math.sin(psi))
        y_next = y + r_min * (math.cos(psi) - math.cos(psi_next))
        return x_next, y_next, psi_next

    # SEG_R (clockwise, heading decreases)
    psi_next = psi - seg_len_norm
    x_next = x + r_min * (math.sin(psi) - math.sin(psi_next))
    y_next = y + r_min * (math.cos(psi_next) - math.cos(psi))
    return x_next, y_next, psi_next


@njit(cache=True)
def _solve_word_normalized(
    word_id: int,
    d: float,
    alpha: float,
    beta: float,
    sa: float,
    ca: float,
    sb: float,
    cb: float,
    c_ab: float,
) -> Tuple[float, float, float, float]:
    """
    Evaluates one canonical Dubins word in normalized coordinates (R_min = 1).
    Returns (total_norm_len, t, p, q); returns (_INF, 0, 0, 0) if infeasible.
    """
    if word_id == WORD_LSL:
        tmp0 = d + sa - sb
        p_sq = 2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sa - sb)
        if p_sq < -1e-12:
            return _INF, 0.0, 0.0, 0.0
        p = math.sqrt(max(0.0, p_sq))
        tmp1 = math.atan2(cb - ca, tmp0)
        t = mod2pi(-alpha + tmp1)
        q = mod2pi(beta - tmp1)
        return t + p + q, t, p, q

    if word_id == WORD_RSR:
        tmp0 = d - sa + sb
        p_sq = 2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sb - sa)
        if p_sq < -1e-12:
            return _INF, 0.0, 0.0, 0.0
        p = math.sqrt(max(0.0, p_sq))
        tmp1 = math.atan2(ca - cb, tmp0)
        t = mod2pi(alpha - tmp1)
        q = mod2pi(-beta + tmp1)
        return t + p + q, t, p, q

    if word_id == WORD_LSR:
        p_sq = -2.0 + d * d + 2.0 * c_ab + 2.0 * d * (sa + sb)
        if p_sq < -1e-12:
            return _INF, 0.0, 0.0, 0.0
        p = math.sqrt(max(0.0, p_sq))
        tmp2 = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        t = mod2pi(-alpha + tmp2)
        q = mod2pi(-beta + tmp2)
        return t + p + q, t, p, q

    if word_id == WORD_RSL:
        p_sq = -2.0 + d * d + 2.0 * c_ab - 2.0 * d * (sa + sb)
        if p_sq < -1e-12:
            return _INF, 0.0, 0.0, 0.0
        p = math.sqrt(max(0.0, p_sq))
        tmp2 = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        t = mod2pi(alpha - tmp2)
        q = mod2pi(beta - tmp2)
        return t + p + q, t, p, q

    if word_id == WORD_RLR:
        tmp = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sa - sb)) / 8.0
        if abs(tmp) > 1.0 + 1e-12:
            return _INF, 0.0, 0.0, 0.0
        tmp = max(-1.0, min(1.0, tmp))
        p = mod2pi(_TWO_PI - math.acos(tmp))
        t = mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + 0.5 * p)
        q = mod2pi(alpha - beta - t + p)
        return t + p + q, t, p, q

    # WORD_LRL
    tmp = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sb - sa)) / 8.0
    if abs(tmp) > 1.0 + 1e-12:
        return _INF, 0.0, 0.0, 0.0
    tmp = max(-1.0, min(1.0, tmp))
    p = mod2pi(_TWO_PI - math.acos(tmp))
    t = mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + 0.5 * p)
    q = mod2pi(beta - alpha - t + p)
    return t + p + q, t, p, q


@njit(cache=True)
def dubins_solve_word(
    word_id: int,
    x0: float,
    y0: float,
    psi0: float,
    x1: float,
    y1: float,
    psi1: float,
    r_min: float,
) -> Tuple[float, float, float, float]:
    """
    Computes a specific Dubins word (0..5) between two poses.
    Returns (physical_length_ft, t_norm, p_norm, q_norm); length is _INF if infeasible.
    """
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-12 and abs(wrap_pi(psi1 - psi0)) < 1e-12:
        return 0.0, 0.0, 0.0, 0.0

    d = dist / r_min
    theta = math.atan2(dy, dx) if dist >= 1e-12 else 0.0
    alpha = mod2pi(psi0 - theta)
    beta = mod2pi(psi1 - theta)

    sa = math.sin(alpha)
    ca = math.cos(alpha)
    sb = math.sin(beta)
    cb = math.cos(beta)
    c_ab = math.cos(alpha - beta)

    tot_norm, t, p, q = _solve_word_normalized(word_id, d, alpha, beta, sa, ca, sb, cb, c_ab)
    if tot_norm >= _INF * 0.5:
        return _INF, 0.0, 0.0, 0.0
    return tot_norm * r_min, t, p, q


@njit(cache=True)
def dubins_shortest_path(
    x0: float,
    y0: float,
    psi0: float,
    x1: float,
    y1: float,
    psi1: float,
    r_min: float,
) -> Tuple[float, int, float, float, float]:
    """
    Computes the globally shortest 2D Dubins path across all 6 canonical words.

    Returns:
        (length_ft, word_id, t_norm, p_norm, q_norm)
        where t_norm, p_norm, q_norm are normalized segment lengths (multiplied by r_min for feet).
    """
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-12 and abs(wrap_pi(psi1 - psi0)) < 1e-12:
        return 0.0, WORD_LSL, 0.0, 0.0, 0.0

    d = dist / r_min
    theta = math.atan2(dy, dx) if dist >= 1e-12 else 0.0
    alpha = mod2pi(psi0 - theta)
    beta = mod2pi(psi1 - theta)

    sa = math.sin(alpha)
    ca = math.cos(alpha)
    sb = math.sin(beta)
    cb = math.cos(beta)
    c_ab = math.cos(alpha - beta)

    best_tot = _INF
    best_word = WORD_LSL
    best_t = 0.0
    best_p = 0.0
    best_q = 0.0

    for wid in range(6):
        tot, t, p, q = _solve_word_normalized(wid, d, alpha, beta, sa, ca, sb, cb, c_ab)
        if tot < best_tot:
            best_tot = tot
            best_word = wid
            best_t = t
            best_p = p
            best_q = q

    return best_tot * r_min, best_word, best_t, best_p, best_q


@njit(cache=True)
def dubins_path_length(
    x0: float,
    y0: float,
    psi0: float,
    x1: float,
    y1: float,
    psi1: float,
    r_min: float,
) -> float:
    """Fast scalar shortest Dubins arc length [ft]."""
    length, _, _, _, _ = dubins_shortest_path(x0, y0, psi0, x1, y1, psi1, r_min)
    return length


@njit(cache=True)
def dubins_eval_at(
    x0: float,
    y0: float,
    psi0: float,
    word_id: int,
    t_norm: float,
    p_norm: float,
    q_norm: float,
    r_min: float,
    s_ft: float,
) -> Tuple[float, float, float]:
    """Evaluates exact pose (x, y, psi) at physical arc length s_ft along a Dubins path."""
    s_norm = max(0.0, s_ft / r_min)
    s0 = _WORD_SEGMENTS[word_id, 0]
    s1 = _WORD_SEGMENTS[word_id, 1]
    s2 = _WORD_SEGMENTS[word_id, 2]

    if s_norm <= t_norm:
        x, y, psi = _advance_segment(x0, y0, psi0, s0, s_norm, r_min)
        return x, y, wrap_pi(psi)

    x, y, psi = _advance_segment(x0, y0, psi0, s0, t_norm, r_min)
    rem = s_norm - t_norm
    if rem <= p_norm:
        x, y, psi = _advance_segment(x, y, psi, s1, rem, r_min)
        return x, y, wrap_pi(psi)

    x, y, psi = _advance_segment(x, y, psi, s1, p_norm, r_min)
    rem = min(rem - p_norm, q_norm)
    x, y, psi = _advance_segment(x, y, psi, s2, rem, r_min)
    return x, y, wrap_pi(psi)


@njit(cache=True)
def dubins_sample_path(
    x0: float,
    y0: float,
    psi0: float,
    word_id: int,
    t_norm: float,
    p_norm: float,
    q_norm: float,
    r_min: float,
    ds: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Uniformly samples (xs, ys, psis, s_arr) along a Dubins path at spacing <= ds [ft].
    Always includes both start (s = 0) and exact terminal pose (s = L).
    """
    total_len = (t_norm + p_norm + q_norm) * r_min
    if total_len <= 1e-12:
        xs = np.empty(1, dtype=np.float64)
        ys = np.empty(1, dtype=np.float64)
        psis = np.empty(1, dtype=np.float64)
        s_arr = np.empty(1, dtype=np.float64)
        xs[0] = x0
        ys[0] = y0
        psis[0] = wrap_pi(psi0)
        s_arr[0] = 0.0
        return xs, ys, psis, s_arr

    n_seg = max(1, int(math.ceil(total_len / max(ds, 1e-3))))
    n_pts = n_seg + 1
    xs = np.empty(n_pts, dtype=np.float64)
    ys = np.empty(n_pts, dtype=np.float64)
    psis = np.empty(n_pts, dtype=np.float64)
    s_arr = np.empty(n_pts, dtype=np.float64)

    s0 = _WORD_SEGMENTS[word_id, 0]
    s1 = _WORD_SEGMENTS[word_id, 1]
    s2 = _WORD_SEGMENTS[word_id, 2]

    # Precompute segment transition poses once so sampling is O(N) without redundant trig
    x_t, y_t, psi_t = _advance_segment(x0, y0, psi0, s0, t_norm, r_min)
    x_p, y_p, psi_p = _advance_segment(x_t, y_t, psi_t, s1, p_norm, r_min)

    inv_r = 1.0 / r_min
    step = total_len / n_seg
    for i in range(n_pts):
        s_ft = total_len if i == n_seg else i * step
        s_arr[i] = s_ft
        s_n = s_ft * inv_r
        if s_n <= t_norm:
            xi, yi, psii = _advance_segment(x0, y0, psi0, s0, s_n, r_min)
        elif s_n <= t_norm + p_norm:
            xi, yi, psii = _advance_segment(x_t, y_t, psi_t, s1, s_n - t_norm, r_min)
        else:
            xi, yi, psii = _advance_segment(x_p, y_p, psi_p, s2, min(s_n - t_norm - p_norm, q_norm), r_min)
        xs[i] = xi
        ys[i] = yi
        psis[i] = wrap_pi(psii)

    return xs, ys, psis, s_arr


@njit(cache=True)
def dubins_steer_truncate(
    x0: float,
    y0: float,
    psi0: float,
    x1: float,
    y1: float,
    psi1: float,
    r_min: float,
    max_step: float,
) -> Tuple[float, float, float, float, int, float, float, float]:
    """
    RRT* Steer primitive: computes the shortest Dubins curve from q0 to q1 and,
    if its arc length exceeds `max_step`, truncates cleanly at `max_step`.

    Returns:
        (x_new, y_new, psi_new, arc_len_ft, word_id, t_trunc, p_trunc, q_trunc)
    """
    length, word_id, t_n, p_n, q_n = dubins_shortest_path(x0, y0, psi0, x1, y1, psi1, r_min)
    if length <= max_step:
        return x1, y1, wrap_pi(psi1), length, word_id, t_n, p_n, q_n

    lim_n = max_step / r_min
    if lim_n <= t_n:
        t_tr, p_tr, q_tr = lim_n, 0.0, 0.0
    elif lim_n <= t_n + p_n:
        t_tr, p_tr, q_tr = t_n, lim_n - t_n, 0.0
    else:
        t_tr, p_tr, q_tr = t_n, p_n, lim_n - t_n - p_n

    xn, yn, psin = dubins_eval_at(x0, y0, psi0, word_id, t_tr, p_tr, q_tr, r_min, max_step)
    return xn, yn, psin, max_step, word_id, t_tr, p_tr, q_tr


@njit(cache=True)
def dubins_free_terminal_heading(
    x0: float,
    y0: float,
    psi0: float,
    xg: float,
    yg: float,
    r_min: float,
) -> Tuple[float, int, float, float, float, float]:
    """
    Exact shortest 2D Dubins path from pose (x0, y0, psi0) to position (xg, yg)
    with UNCONSTRAINED terminal heading (used for direct goal connection in RRT*).

    Evaluates all four exact optimal families {LS, RS, RL, LR}:
      - LS (WORD_LSL, q=0) when (xg, yg) is outside or on the Left turning circle
      - RS (WORD_RSR, q=0) when (xg, yg) is outside or on the Right turning circle
      - RL (WORD_RLR, q=0) when R_min <= d_R <= 3*R_min
      - LR (WORD_LRL, q=0) when R_min <= d_L <= 3*R_min

    Returns:
        (length_ft, word_id, t_norm, p_norm, q_norm, psi_goal)
    """
    dx = xg - x0
    dy = yg - y0
    if math.hypot(dx, dy) < 1e-12:
        return 0.0, WORD_LSL, 0.0, 0.0, 0.0, wrap_pi(psi0)

    best_len = _INF
    best_word = WORD_LSL
    best_t = 0.0
    best_p = 0.0
    best_q = 0.0
    best_psi = wrap_pi(psi0)

    cx_l = x0 - r_min * math.sin(psi0)
    cy_l = y0 + r_min * math.cos(psi0)
    dl = math.hypot(xg - cx_l, yg - cy_l)

    cx_r = x0 + r_min * math.sin(psi0)
    cy_r = y0 - r_min * math.cos(psi0)
    dr = math.hypot(xg - cx_r, yg - cy_r)

    # 1. Left-Straight (LS -> WORD_LSL with q = 0)
    if dl >= r_min - 1e-9:
        dl_eff = max(dl, r_min)
        p_ft = math.sqrt(max(0.0, dl_eff * dl_eff - r_min * r_min))
        phi_c = math.atan2(yg - cy_l, xg - cx_l)
        alpha_tan = phi_c - math.acos(min(1.0, r_min / dl_eff))
        psi_exit = alpha_tan + 0.5 * math.pi
        t_n = mod2pi(psi_exit - psi0)
        p_n = p_ft / r_min
        tot_ft = (t_n + p_n) * r_min
        if tot_ft < best_len:
            best_len = tot_ft
            best_word = WORD_LSL
            best_t = t_n
            best_p = p_n
            best_q = 0.0
            best_psi = wrap_pi(psi_exit)

    # 2. Right-Straight (RS -> WORD_RSR with q = 0)
    if dr >= r_min - 1e-9:
        dr_eff = max(dr, r_min)
        p_ft = math.sqrt(max(0.0, dr_eff * dr_eff - r_min * r_min))
        phi_c = math.atan2(yg - cy_r, xg - cx_r)
        alpha_tan = phi_c + math.acos(min(1.0, r_min / dr_eff))
        psi_exit = alpha_tan - 0.5 * math.pi
        t_n = mod2pi(psi0 - psi_exit)
        p_n = p_ft / r_min
        tot_ft = (t_n + p_n) * r_min
        if tot_ft < best_len:
            best_len = tot_ft
            best_word = WORD_RSR
            best_t = t_n
            best_p = p_n
            best_q = 0.0
            best_psi = wrap_pi(psi_exit)

    # 3. Right-Left (RL -> WORD_RLR with q = 0)
    if r_min - 1e-9 <= dr <= 3.0 * r_min + 1e-9:
        dr_eff = max(r_min, min(3.0 * r_min, dr))
        cos_g = (3.0 * r_min * r_min + dr_eff * dr_eff) / (4.0 * r_min * dr_eff)
        cos_g = max(-1.0, min(1.0, cos_g))
        gamma = math.acos(cos_g)
        phi_r = math.atan2(yg - cy_r, xg - cx_r)
        for sign in (-1.0, 1.0):
            th_c2 = phi_r + sign * gamma
            psi_tan = th_c2 - 0.5 * math.pi
            t_n = mod2pi(psi0 - psi_tan)
            c2x = cx_r + 2.0 * r_min * math.cos(th_c2)
            c2y = cy_r + 2.0 * r_min * math.sin(th_c2)
            phi_g2 = math.atan2(yg - c2y, xg - c2x)
            p_n = mod2pi(phi_g2 - (th_c2 + math.pi))
            tot_ft = (t_n + p_n) * r_min
            if tot_ft < best_len:
                best_len = tot_ft
                best_word = WORD_RLR
                best_t = t_n
                best_p = p_n
                best_q = 0.0
                best_psi = wrap_pi(phi_g2 + 0.5 * math.pi)

    # 4. Left-Right (LR -> WORD_LRL with q = 0)
    if r_min - 1e-9 <= dl <= 3.0 * r_min + 1e-9:
        dl_eff = max(r_min, min(3.0 * r_min, dl))
        cos_g = (3.0 * r_min * r_min + dl_eff * dl_eff) / (4.0 * r_min * dl_eff)
        cos_g = max(-1.0, min(1.0, cos_g))
        gamma = math.acos(cos_g)
        phi_l = math.atan2(yg - cy_l, xg - cx_l)
        for sign in (-1.0, 1.0):
            th_c2 = phi_l + sign * gamma
            psi_tan = th_c2 + 0.5 * math.pi
            t_n = mod2pi(psi_tan - psi0)
            c2x = cx_l + 2.0 * r_min * math.cos(th_c2)
            c2y = cy_l + 2.0 * r_min * math.sin(th_c2)
            phi_g2 = math.atan2(yg - c2y, xg - c2x)
            p_n = mod2pi((th_c2 + math.pi) - phi_g2)
            tot_ft = (t_n + p_n) * r_min
            if tot_ft < best_len:
                best_len = tot_ft
                best_word = WORD_LRL
                best_t = t_n
                best_p = p_n
                best_q = 0.0
                best_psi = wrap_pi(phi_g2 - 0.5 * math.pi)

    return best_len, best_word, best_t, best_p, best_q, best_psi