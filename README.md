# Bimanual Reaching via Behavioral Cloning in MuJoCo

A from-scratch imitation-learning pipeline for a bimanual robotic reaching task in
MuJoCo: scripted IK expert → demonstration dataset → behavioral-cloning (BC) MLP
policy → quantitative data-efficiency sweep and qualitative video evaluation.

Built in one sitting as a small-scale recreation of the standard humanoid-teleop
IL workflow (teleop demonstrations → dataset → policy learning), with the human
teleoperator replaced by an analytical inverse-kinematics expert so the pipeline
can be run end-to-end without hardware.

## Result

![BC vs # demos](results/results.png)

| # expert demos | BC success rate | mean final dist (m) | expert |
|---:|---:|---:|---:|
| 5   | 2%   | 0.270 | 100% |
| 10  | 2%   | 0.226 | 100% |
| 25  | 14%  | 0.091 | 100% |
| 50  | 46%  | 0.057 | 100% |
| 100 | 86%  | 0.030 | 100% |
| 200 | 98%  | 0.014 | 100% |
| 400 | 100% | 0.009 | 100% |

50 evaluation episodes per data point, success threshold = 5 cm on both end-effectors,
60-step episodes (3 sim-seconds). Trained on CPU in ~1 minute per data point.

## Task

Two planar 2-link arms, anchored at `(-0.5, 0)` and `(+0.5, 0)`. Per episode,
each arm is given a randomly placed colored target inside its reachable annulus
(0.15–0.45 m). The policy must drive both end-effectors within 5 cm of their
respective targets and hold there.

- **Observation** (R^8): four joint angles + xy of both targets.
- **Action** (R^4): desired joint angles, tracked by per-joint PD position actuators.
- **Reward / success signal**: 0/1 per episode; episode succeeds if both EE-target
  distances drop below 5 cm at any timestep.

## Pipeline

1. **`model.xml`** — MuJoCo MJCF for the bimanual rig. Position actuators (kp=25, kv=2),
   contact disabled on arm geometry (planar motion only).
2. **`env.py`** — Gym-style env wrapper + analytical 2-link IK expert. The expert maps
   `(target_xy, base_xy)` to joint angles via the closed-form 2-link solution and is
   used as the demonstrator.
3. **`collect.py`** — Rolls out the IK expert across N randomized episodes and dumps
   `(obs, action)` transitions to disk.
4. **`train.py`** — Trains a 4-layer MLP (8 → 256 → 256 → 256 → 4, ReLU) with MSE on
   joint-angle targets. Input is normalized by per-feature mean/std computed on the
   training set. Sweeps over `[5, 10, 25, 50, 100, 200, 400]` demo episodes and writes
   `results/sweep_results.json` and `results/results.png`.
5. **`eval_gif.py`** — Renders trained-policy rollouts and expert rollouts to GIF for
   side-by-side visual inspection.

## What this shows

- **Sample efficiency curve.** Classic S-shape: <25 demos the policy cannot generalize
  (covariate shift dominates), 50–200 demos give the steepest gains, ≥200 demos
  saturate at expert performance.
- **Covariate-shift sensitivity.** Final-state errors at low demo counts (≥20 cm) are
  much larger than the per-step training MSE would predict, exactly the symptom that
  motivates DAgger / Diffusion Policy / ACT in real bimanual IL.
- **Honest reproduction of the IL loop.** Same shape as real bimanual-manipulation
  pipelines (ALOHA / ACT, Diffusion Policy): demonstrate → dataset → BC → evaluate
  rollout success. The only swap is the demonstrator (IK expert instead of human
  teleop) so the whole thing runs on a laptop with no hardware.

## Reproducing

```bash
pip install mujoco torch numpy matplotlib imageio
python train.py --demo-sizes 5 10 25 50 100 200 400 --epochs 200
python eval_gif.py --episodes 6
```

End-to-end runtime on a CPU laptop: ~5 minutes for the full sweep, ~30 seconds for
GIF rendering.

## Files

```
model.xml              MuJoCo bimanual planar rig
env.py                 Env wrapper + IK expert
collect.py             Demo-collection script
train.py               BC training + data-size sweep + plotting
eval_gif.py            Rollout rendering for both expert and BC policy
smoke_test.py          Sanity-check the 2-link IK math
results/
  results.png          Data-efficiency curve + training loss
  sweep_results.json   Per-data-size eval metrics
  policy_best.pt       BC policy weights (n=400)
  bc_rollouts.gif      Six trained-policy episodes
  expert_rollouts.gif  Same six episodes driven by the IK expert
  train_losses.npy     Per-epoch training loss for the n=400 run
```

## Possible extensions

- Swap IK expert for keyboard / SpaceMouse teleop and re-run on real demos.
- Replace the MLP BC with an Action Chunking Transformer (ACT) or Diffusion Policy
  and compare data efficiency.
- Add domain randomization (link length, damping, target noise) and measure the
  robustness gap between BC and a residual RL policy on top.
- Lift to 3D with a 7-DoF humanoid model (Unitree H1 / G1 bimanual setup from the
  MuJoCo Menagerie).
