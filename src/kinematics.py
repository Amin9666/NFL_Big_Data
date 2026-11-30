"""Smoothing and cut detection shared by Combine drills and game routes."""
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from src.config import CUT_MIN_ANGLE, FRAME_SECONDS, SMOOTH_WINDOW

HEADING_OFFSET = 3
PRE_CUT_FRAMES = 20
MIN_MOVING_SPEED = 1.0
RECOVERY_FRACTION = 0.8
MIN_CUT_SEPARATION = 10


def smooth_velocity(x: np.ndarray, y: np.ndarray, window: int = SMOOTH_WINDOW):
    """Savitzky-Golay smoothed velocity; preserves peaks better than a moving average."""
    if len(x) < window:
        return np.gradient(x, FRAME_SECONDS), np.gradient(y, FRAME_SECONDS)
    vx = savgol_filter(x, window, polyorder=2, deriv=1, delta=FRAME_SECONDS)
    vy = savgol_filter(y, window, polyorder=2, deriv=1, delta=FRAME_SECONDS)
    return vx, vy


def turn_angles(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Angle (deg) between velocity HEADING_OFFSET frames before and after each frame."""
    n, k = len(vx), HEADING_OFFSET
    angles = np.zeros(n)
    if n <= 2 * k:
        return angles
    before = np.stack([vx[: n - 2 * k], vy[: n - 2 * k]], axis=1)
    after = np.stack([vx[2 * k :], vy[2 * k :]], axis=1)
    sb, sa = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    cos = np.einsum("ij,ij->i", before, after) / np.maximum(sb * sa, 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    ang[(sb < MIN_MOVING_SPEED) | (sa < MIN_MOVING_SPEED)] = 0
    angles[k : n - k] = ang
    return angles


def detect_cuts(speed: np.ndarray, angles: np.ndarray) -> list[dict]:
    """Each cut: turn angle, speed kept through the cut, and time to get back to 80% of pre-cut speed."""
    peaks, _ = find_peaks(angles, height=CUT_MIN_ANGLE, distance=MIN_CUT_SEPARATION)
    cuts = []
    for p in peaks:
        lo, hi = max(0, p - HEADING_OFFSET), min(len(speed), p + HEADING_OFFSET + 1)
        bottom = lo + int(np.argmin(speed[lo:hi]))
        pre = speed[max(0, p - PRE_CUT_FRAMES) : lo + 1]
        if len(pre) == 0 or pre.max() < MIN_MOVING_SPEED:
            continue
        pre_peak = pre.max()
        recovered = np.nonzero(speed[bottom:] >= RECOVERY_FRACTION * pre_peak)[0]
        cuts.append(
            {
                "frame": int(p),
                "turn_angle": float(angles[p]),
                "speed_retention": float(speed[bottom] / pre_peak),
                "recovery_time": float(recovered[0] * FRAME_SECONDS) if len(recovered) else np.nan,
            }
        )
    return cuts


def run_kinematics(x: np.ndarray, y: np.ndarray, window: int = SMOOTH_WINDOW):
    vx, vy = smooth_velocity(x, y, window)
    speed = np.hypot(vx, vy)
    accel = np.gradient(speed, FRAME_SECONDS)
    return vx, vy, speed, accel
