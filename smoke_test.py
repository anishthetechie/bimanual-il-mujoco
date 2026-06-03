"""Quick smoke tests, no MuJoCo dependency for the IK math test."""
import numpy as np
from env import ik_2link, L1, L2, ARM1_BASE, ARM2_BASE


def forward_kin(q1, q2, base_xy):
    elbow = base_xy + np.array([L1 * np.cos(q1), L1 * np.sin(q1)])
    ee = elbow + np.array([L2 * np.cos(q1 + q2), L2 * np.sin(q1 + q2)])
    return ee


def test_ik_roundtrip():
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(200):
        r = rng.uniform(0.15, 0.45)
        theta = rng.uniform(-2.0, 2.0)
        for base in (ARM1_BASE, ARM2_BASE):
            tgt = base + r * np.array([np.cos(theta), np.sin(theta)])
            q1, q2 = ik_2link(tgt, base, elbow_sign=+1)
            ee = forward_kin(q1, q2, base)
            errs.append(np.linalg.norm(ee - tgt))
    errs = np.array(errs)
    print(f"IK roundtrip: mean err {errs.mean():.6f}  max {errs.max():.6f}")
    assert errs.max() < 1e-4, f"IK error too large: {errs.max()}"
    print("IK math OK")


if __name__ == "__main__":
    test_ik_roundtrip()
