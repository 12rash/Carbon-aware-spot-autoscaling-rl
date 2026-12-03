
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from autoscale_env import AutoscaleEnv

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
# use the same settings as the test set that day belongs to
env = AutoscaleEnv(spike_prob=0.02 if 2000 <= seed < 2020 else 0.005,
                   interrupt_prob=0.06 if 3000 <= seed < 3020 else 0.02)
obs, _ = env.reset(seed=seed)          # the whole day is generated here

n = env.T                              # 288 steps of 5 minutes
hours = np.arange(n) * 5 / 60
base = 500 + 300 * np.sin(2 * np.pi * (hours - 8) / 24)    # smooth daily wave
load, price, carbon = env.load[:n], env.price[:n], env.carbon[:n]

path = f"results/traffic_day_{seed}.csv"
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "time", "base_wave", "traffic", "servers_needed",
                "spot_price", "carbon"])
    for t in range(n):
        w.writerow([t, f"{t * 5 // 60:02d}:{t * 5 % 60:02d}", round(base[t]),
                    round(load[t]), int(np.ceil(load[t] / env.CAP)),
                    round(price[t], 3), round(carbon[t], 3)])

print(f"Day {seed}: {n} steps")
print(f"traffic    min {load.min():.0f}   average {load.mean():.0f}   max {load.max():.0f}")
print(f"spot price {price.min():.2f} to {price.max():.2f}")
print(f"carbon     {carbon.min():.2f} to {carbon.max():.2f}")
names = ["load", "load change", "backlog", "utilisation", "on-demand", "spot",
         "booting", "spot price", "carbon", "time sin", "time cos",
         "arriving next", "booting spot"]
print("\nFirst state the agent sees (13 numbers, scaled):")
for name, value in zip(names, obs):
    print(f"  {name:14s}{value:7.3f}")
print(f"\nsaved {path}")

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
axes[0].plot(hours, load, label="traffic (what the env uses)")
axes[0].plot(hours, base, "--", label="smooth daily wave, before noise and spikes")
axes[0].set_title(f"Simulated traffic, day {seed} (units per 5 minutes)")
axes[0].legend()
axes[1].plot(hours, price, color="purple")
axes[1].set_title("Spot price (on-demand = 1.0)")
axes[2].plot(hours, carbon, color="green")
axes[2].set_title("Carbon intensity")
axes[2].set_xlabel("hour of day")
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"results/traffic_day_{seed}.png", dpi=150)
print(f"saved results/traffic_day_{seed}.png")
plt.show()