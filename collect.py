"""Roll out the IK expert and dump (obs, action) pairs to disk."""
import argparse
import os
import numpy as np
from env import BimanualEnv, expert_action, EPISODE_STEPS


def collect(n_episodes, seed=0, verbose=True):
    env = BimanualEnv(seed=seed)
    obs_buf, act_buf = [], []
    successes = 0
    for ep in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + ep)
        ep_success = False
        for _ in range(EPISODE_STEPS):
            act = expert_action(obs)
            obs_buf.append(obs.copy())
            act_buf.append(act.copy())
            obs, succ, done, info = env.step(act)
            if succ:
                ep_success = True
            if done:
                break
        if ep_success:
            successes += 1
        if verbose and (ep + 1) % 50 == 0:
            print(f"  collected {ep + 1}/{n_episodes}  expert succ-so-far: {successes / (ep + 1):.2f}")
    env.close()
    obs_arr = np.stack(obs_buf).astype(np.float32)
    act_arr = np.stack(act_buf).astype(np.float32)
    return obs_arr, act_arr, successes / n_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", default="data/expert_demos.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"Collecting {args.episodes} episodes of expert IK rollouts...")
    obs, act, succ = collect(args.episodes, seed=args.seed)
    print(f"Dataset: obs {obs.shape}, act {act.shape}, expert success rate: {succ:.3f}")
    np.savez(args.out, obs=obs, act=act)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
