import csv, os
from stable_baselines3 import DQN, PPO
from baselines import METHODS, HEADER, show, evaluate
from train import model_policy

TEST_SETS = {   # name: (seeds, environment settings)
    "normal":        (range(1000, 1020), {}),
    "spike_heavy":   (range(2000, 2020), {"spike_prob": 0.02}),
    "unstable_spot": (range(3000, 3020), {"interrupt_prob": 0.06}),
}

methods = dict(METHODS)
for name, algo in (("DQN", DQN), ("PPO", PPO)):
    path = f"models/{name.lower()}_best.zip"
    if os.path.exists(path):
        methods[name] = (model_policy(algo.load(path, device="cpu")), 3)

os.makedirs("results", exist_ok=True)
rows = []
for set_name, (seeds, settings) in TEST_SETS.items():
    print(f"\n=== {set_name} ===\n{HEADER}")
    for name, (make, start) in methods.items():
        m = evaluate(make, start, seeds, **settings)
        show(name, m)
        row = {"test_set": set_name, "method": name}
        for k, (mean, std) in m.items():
            row[k], row[k + "_std"] = round(float(mean), 3), round(float(std), 3)
        rows.append(row)
with open("results/comparison.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("\nsaved results/comparison.csv")