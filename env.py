"""Bimanual planar reaching env in MuJoCo.

Two 2-link arms, base-anchored at (-0.5, 0) and (0.5, 0). Each must drive its
end-effector to a randomly placed colored target. Observation is joint angles
plus target xy positions. Actions are desired joint angles applied via position
actuators.
"""
import os
import numpy as np
import mujoco

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.xml")

L1 = 0.25  # link 1 length
L2 = 0.25  # link 2 length
ARM1_BASE = np.array([-0.5, 0.0])
ARM2_BASE = np.array([0.5, 0.0])
TARGET_Z = 0.10
SUCCESS_RADIUS = 0.05
EPISODE_STEPS = 60


class BimanualEnv:
    def __init__(self, seed=0):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self._renderer = None

        self.j1_id = self.model.joint("arm1_j1").qposadr[0]
        self.j2_id = self.model.joint("arm1_j2").qposadr[0]
        self.j3_id = self.model.joint("arm2_j1").qposadr[0]
        self.j4_id = self.model.joint("arm2_j2").qposadr[0]

        self.ee1_id = self.model.site("arm1_ee").id
        self.ee2_id = self.model.site("arm2_ee").id

        self.t1_mocap = self.model.body("target1").mocapid[0]
        self.t2_mocap = self.model.body("target2").mocapid[0]

        self.t1_xy = np.zeros(2)
        self.t2_xy = np.zeros(2)
        self.step_count = 0

    def _sample_target(self, base_xy):
        # Reject-sample a point within reach (0.15..0.45 from base) in front of robot
        for _ in range(100):
            r = self.rng.uniform(0.15, 0.45)
            theta = self.rng.uniform(-np.pi * 0.7, np.pi * 0.7)
            xy = base_xy + r * np.array([np.cos(theta), np.sin(theta)])
            # Keep targets in a sane workspace box
            if -0.9 <= xy[0] <= 0.9 and -0.55 <= xy[1] <= 0.55:
                return xy
        return base_xy + np.array([0.3, 0.0])

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        # Small random initial joint angles
        self.data.qpos[self.j1_id] = self.rng.uniform(-0.3, 0.3)
        self.data.qpos[self.j2_id] = self.rng.uniform(-0.3, 0.3)
        self.data.qpos[self.j3_id] = self.rng.uniform(-0.3, 0.3)
        self.data.qpos[self.j4_id] = self.rng.uniform(-0.3, 0.3)

        self.t1_xy = self._sample_target(ARM1_BASE)
        self.t2_xy = self._sample_target(ARM2_BASE)
        self.data.mocap_pos[self.t1_mocap] = [self.t1_xy[0], self.t1_xy[1], TARGET_Z]
        self.data.mocap_pos[self.t2_mocap] = [self.t2_xy[0], self.t2_xy[1], TARGET_Z]

        # Set ctrl to current qpos so robot does not jerk
        self.data.ctrl[:] = [
            self.data.qpos[self.j1_id],
            self.data.qpos[self.j2_id],
            self.data.qpos[self.j3_id],
            self.data.qpos[self.j4_id],
        ]
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        return self._obs()

    def _obs(self):
        q = np.array([
            self.data.qpos[self.j1_id],
            self.data.qpos[self.j2_id],
            self.data.qpos[self.j3_id],
            self.data.qpos[self.j4_id],
        ])
        return np.concatenate([q, self.t1_xy, self.t2_xy]).astype(np.float32)

    def step(self, action):
        action = np.clip(action, [-3.14, -3.0, -3.14, -3.0], [3.14, 3.0, 3.14, 3.0])
        self.data.ctrl[:] = action
        # 5 sim steps per env step (control freq = 20 Hz, sim = 100 Hz)
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        obs = self._obs()
        ee1, ee2 = self.get_ee_xy()
        d1 = np.linalg.norm(ee1 - self.t1_xy)
        d2 = np.linalg.norm(ee2 - self.t2_xy)
        success = (d1 < SUCCESS_RADIUS) and (d2 < SUCCESS_RADIUS)
        done = self.step_count >= EPISODE_STEPS
        info = {"d1": d1, "d2": d2, "success": success}
        return obs, success, done, info

    def get_ee_xy(self):
        ee1 = self.data.site_xpos[self.ee1_id][:2].copy()
        ee2 = self.data.site_xpos[self.ee2_id][:2].copy()
        return ee1, ee2

    def render_frame(self, width=640, height=480):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera="topdown")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def ik_2link(target_xy, base_xy, elbow_sign=+1):
    """Analytical 2-link planar IK. Returns (q1, q2)."""
    dx, dy = target_xy[0] - base_xy[0], target_xy[1] - base_xy[1]
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    # Clamp to reachable annulus
    r_clamped = np.clip(r, abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    if r > 0:
        scale = r_clamped / r
        dx, dy = dx * scale, dy * scale
        r2 = r_clamped * r_clamped
    c2 = (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    c2 = np.clip(c2, -1.0, 1.0)
    q2 = elbow_sign * np.arccos(c2)
    q1 = np.arctan2(dy, dx) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return q1, q2


def expert_action(obs):
    """IK-based expert that maps observation to desired joint angles."""
    t1 = obs[4:6]
    t2 = obs[6:8]
    q1a, q1b = ik_2link(t1, ARM1_BASE, elbow_sign=+1)
    q2a, q2b = ik_2link(t2, ARM2_BASE, elbow_sign=-1)
    return np.array([q1a, q1b, q2a, q2b], dtype=np.float32)
