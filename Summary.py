"""Training summary from the saved files (no retraining).   python summary.py"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO

COLOURS = {"DQN": "#d95f02", "PPO": "#1f77b4"}


def read(path, skip=0):
    with open(path) as f:
        for _ in range(skip):
            next(f)
        return list(csv.DictReader(f))


fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7.5))
for name, algo in (("DQN", DQN), ("PPO", PPO)):
    low = name.lower()
    model = algo.load(f"models/{low}_best", device="cpu")
    net = model.q_net if name == "DQN" else model.policy
    params = sum(p.numel() for p in net.parameters())

    days = read(f"logs/{low}.monitor.csv", skip=1)       # one row per training day
    rewards = np.array([float(d["r"]) for d in days])
    val = read(f"logs/{low}_validation.csv")             # practice test every 10k steps
    steps = [int(v["step"]) for v in val]
    scores = [float(v["reward"]) for v in val]
    best = int(np.argmax(scores))

    print(f"\n========== {name} TRAINING SUMMARY ==========")
    print(f"Network                : 13 inputs -> 64 -> 64 -> 5 actions"
          f"{'  (+ value network)' if name == 'PPO' else ''}")
    print(f"Trainable parameters   : {params:,}")
    print(f"Learning rate / gamma  : {model.learning_rate} / {model.gamma}")
    print(f"Training steps         : {steps[-1]:,}")
    print(f"Training days (episodes): {len(rewards):,}")
    print(f"Training time          : {float(days[-1]['t']) / 60:.1f} minutes")
    print(f"Reward, first 100 days : {rewards[:100].mean():.1f}")
    print(f"Reward, last 100 days  : {rewards[-100:].mean():.1f}")
    print(f"Best validation reward : {scores[best]:.1f}  at step {steps[best]:,}")
    print(f"Last validation reward : {scores[-1]:.1f}")

    smooth = np.convolve(rewards, np.ones(50) / 50, mode="valid")
    top.plot(range(50, len(rewards) + 1), smooth, color=COLOURS[name], label=name)
    bottom.plot(steps, scores, color=COLOURS[name], marker="o", ms=3, label=name)
    bottom.plot(steps[best], scores[best], "*", ms=16, color=COLOURS[name])

top.set_title("Learning curve: reward per training day (50-day average)")
top.set_xlabel("training day")
bottom.set_title("Validation reward every 10,000 steps (star = saved best model)")
bottom.set_xlabel("training step")
for ax in (top, bottom):
    ax.set_ylabel("reward (higher is better)")
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/learning_curve.png", dpi=150)
print("\nsaved results/learning_curve.png")
plt.show()