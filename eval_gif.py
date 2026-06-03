"""Render a rollout of the trained BC policy to a GIF for the deliverable."""
import argparse
import os
import numpy as np
import torch
import imageio.v2 as imageio

from env import BimanualEnv, EPISODE_STEPS, expert_action
from train import BCPolicy


def rollout_frames(policy, env, seed, max_steps=EPISODE_STEPS):
    obs = env.reset(seed=seed)
    frames = [env.render_frame()]
    succ = False
    with torch.no_grad():
        for _ in range(max_steps):
            if policy is None:
                act = expert_action(obs)
            else:
                x = torch.from_numpy(obs).unsqueeze(0)
                act = policy(x).numpy()[0]
            obs, s, done, info = env.step(act)
            frames.append(env.render_frame())
            if s:
                succ = True
            if done:
                break
    return frames, succ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="results/policy_best.pt")
    ap.add_argument("--out", default="results/bc_rollouts.gif")
    ap.add_argument("--out-expert", default="results/expert_rollouts.gif")
    ap.add_argument("--episodes", type=int, default=4)
    args = ap.parse_args()

    env = BimanualEnv(seed=42)

    # Expert GIF (reference)
    print("Rendering expert rollouts...")
    all_frames_e = []
    for ep in range(args.episodes):
        f, s = rollout_frames(None, env, seed=4242 + ep)
        print(f"  expert ep {ep}: success={s} ({len(f)} frames)")
        all_frames_e.extend(f)
    imageio.mimsave(args.out_expert, all_frames_e, fps=20, loop=0)
    print(f"Saved expert GIF -> {args.out_expert}")

    # BC policy GIF
    print("Loading trained BC policy...")
    policy = BCPolicy()
    policy.load_state_dict(torch.load(args.policy, map_location="cpu"))
    policy.eval()

    print("Rendering BC rollouts...")
    all_frames = []
    successes = 0
    for ep in range(args.episodes):
        f, s = rollout_frames(policy, env, seed=4242 + ep)
        successes += int(s)
        print(f"  bc ep {ep}: success={s} ({len(f)} frames)")
        all_frames.extend(f)
    imageio.mimsave(args.out, all_frames, fps=20, loop=0)
    print(f"BC success on rendered rollouts: {successes}/{args.episodes}")
    print(f"Saved BC GIF -> {args.out}")

    env.close()


if __name__ == "__main__":
    main()
