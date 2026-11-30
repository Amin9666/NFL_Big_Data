import numpy as np

from src.kinematics import detect_cuts, run_kinematics, turn_angles


def l_shaped_run(speed=6.0, frames_each=30):
    t = np.arange(frames_each) * 0.1
    leg1 = np.stack([speed * t, np.zeros_like(t)], axis=1)
    leg2 = np.stack([np.full_like(t, leg1[-1, 0]), speed * (t + 0.1)], axis=1)
    path = np.vstack([leg1, leg2])
    return path[:, 0], path[:, 1]


def test_detects_single_90_degree_cut():
    x, y = l_shaped_run()
    vx, vy, speed, _ = run_kinematics(x, y)
    cuts = detect_cuts(speed, turn_angles(vx, vy))
    assert len(cuts) == 1
    assert 60 < cuts[0]["turn_angle"] <= 95
    assert abs(cuts[0]["frame"] - 30) <= 3


def test_straight_line_has_no_cut_and_correct_speed():
    t = np.arange(40) * 0.1
    vx, vy, speed, _ = run_kinematics(8.0 * t, np.zeros_like(t))
    assert detect_cuts(speed, turn_angles(vx, vy)) == []
    assert np.allclose(speed[5:-5], 8.0, atol=1e-6)
