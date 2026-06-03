"""Behavioral cloning training + sweep over dataset size.

Trains a small MLP to map obs -> action, sweeping over the number of expert
demos used so we can plot success-rate vs. data quantity (a classic IL
data-efficiency curve).
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from env import BimanualEnv, EPISODE_STEPS
from collect import collect


class BCPolicy(nn.Module):
    def __init__(self, obs_dim=8, act_dim=4, hidden=256, obs_mean=None, obs_std=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        # Fixed input normalization (registered as buffers so they save/load with state_dict)
        if obs_mean is None:
            obs_mean = np.zeros(obs_dim, dtype=np.float32)
        if obs_std is None:
            obs_std = np.ones(obs_dim, dtype=np.float32)
        self.register_buffer("obs_mean", torch.from_numpy(np.asarray(obs_mean, dtype=np.float32)))
        self.register_buffer("obs_std", torch.from_numpy(np.asarray(obs_std, dtype=np.float32)))

    def forward(self, x):
        x = (x - self.obs_mean) / self.obs_std
        return self.net(x)


def train_bc(obs, act, epochs=200, batch_size=256, lr=1e-3, device="cpu", verbose=False):
    obs_mean = obs.mean(axis=0)
    obs_std = obs.std(axis=0) + 1e-6
    ds = TensorDataset(torch.from_numpy(obs), torch.from_numpy(act))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    policy = BCPolicy(obs.shape[1], act.shape[1], obs_mean=obs_mean, obs_std=obs_std).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    losses = []
    for ep in range(epochs):
        ep_loss = 0.0
        n = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = policy(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(xb)
            n += len(xb)
        ep_loss /= max(n, 1)
        losses.append(ep_loss)
        if verbose and (ep + 1) % 50 == 0:
            print(f"  epoch {ep + 1}/{epochs}  loss={ep_loss:.5f}")
    return policy, losses


def eval_policy(policy, n_episodes=50, seed=9999, device="cpu"):
    env = BimanualEnv(seed=seed)
    policy.eval()
    succ_count = 0
    final_d1, final_d2 = [], []
    with torch.no_grad():
        for ep in range(n_episodes):
            obs = env.reset(seed=seed + ep)
            ep_success = False
            info = {"d1": 0.0, "d2": 0.0}
            for _ in range(EPISODE_STEPS):
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                act = policy(x).cpu().numpy()[0]
                obs, succ, done, info = env.step(act)
                if succ:
                    ep_success = True
                if done:
                    break
            if ep_success:
                succ_count += 1
            final_d1.append(info["d1"])
            final_d2.append(info["d2"])
    env.close()
    return {
        "success_rate": succ_count / n_episodes,
        "mean_final_d1": float(np.mean(final_d1)),
        "mean_final_d2": float(np.mean(final_d2)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-sizes", nargs="+", type=int, default=[5, 10, 25, 50, 100, 200])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device

    # Collect the largest size once; subsample for smaller sizes
    max_n = max(args.demo_sizes)
    print(f"Collecting {max_n} expert episodes...")
    obs_all, act_all, expert_succ = collect(max_n, seed=0)
    print(f"Expert success rate (collection): {expert_succ:.3f}")

    results = {"expert_success_rate": expert_succ, "runs": []}
    for n_ep in args.demo_sizes:
        # subsample first n_ep episodes worth of data
        idx_end = n_ep * EPISODE_STEPS
        obs_sub = obs_all[:idx_end]
        act_sub = act_all[:idx_end]
        print(f"\n=== Training BC with {n_ep} demos ({len(obs_sub)} transitions) ===")
        policy, losses = train_bc(obs_sub, act_sub, epochs=args.epochs, device=device, verbose=True)
        metrics = eval_policy(policy, n_episodes=args.eval_episodes, device=device)
        metrics["n_demos"] = n_ep
        metrics["final_train_loss"] = losses[-1]
        print(f"  success_rate={metrics['success_rate']:.3f}  "
              f"final_d1={metrics['mean_final_d1']:.3f}  final_d2={metrics['mean_final_d2']:.3f}")
        results["runs"].append(metrics)
        if n_ep == max_n:
            torch.save(policy.state_dict(), os.path.join(args.out_dir, "policy_best.pt"))
            np.save(os.path.join(args.out_dir, "train_losses.npy"), np.array(losses))

    with open(os.path.join(args.out_dir, "sweep_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.out_dir}/sweep_results.json")

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ns = [r["n_demos"] for r in results["runs"]]
        srs = [r["success_rate"] for r in results["runs"]]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(ns, srs, "o-", linewidth=2, markersize=8, color="#2563eb")
        ax[0].axhline(expert_succ, ls="--", color="green", label=f"expert {expert_succ:.2f}")
        ax[0].set_xscale("log")
        ax[0].set_xlabel("# expert demos")
        ax[0].set_ylabel("BC success rate (50 eval episodes)")
        ax[0].set_title("Data efficiency: BC vs. # demos")
        ax[0].set_ylim(-0.05, 1.05)
        ax[0].grid(alpha=0.3)
        ax[0].legend()
        ax[1].plot(losses, color="#dc2626")
        ax[1].set_xlabel("epoch")
        ax[1].set_ylabel("MSE loss")
        ax[1].set_title(f"Training loss (n={max_n} demos)")
        ax[1].set_yscale("log")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "results.png"), dpi=120)
        print(f"Saved plot to {args.out_dir}/results.png")
    except Exception as e:
        print(f"Plotting skipped: {e}")


if __name__ == "__main__":
    main()
