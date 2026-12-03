import csv, os
import numpy as np
from autoscale_env import AutoscaleEnv

TEST_SEEDS = range(1000, 1020)        # 20 unseen days


# each policy: make(seed) returns a function  env -> action
def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda env: int(rng.integers(5))


def fixed_policy(seed):
    return lambda env: 0              # server count is set at reset


def make_threshold(high=0.7, low=0.3, use_spot=False):
    def threshold_policy(seed):
        wait = 0

        def act(env):
            nonlocal wait
            if wait > 0:
                wait -= 1
                return 0
            busy = env.load[env.t] / (env.CAP * (env.od + env.spot))
            room = env._total() < env.MAX_TOTAL
            od_ok = room and env.od + len(env.boot_od) < env.MAX_OD
            spot_ok = room and env.spot + len(env.boot_spot) < env.MAX_SPOT
            action = 0
            if busy > high:
                if use_spot and spot_ok:      # spot first, then on-demand
                    action = 3
                elif od_ok:
                    action = 1
            elif busy < low:
                if env.od > 1:                # drop the expensive one first
                    action = 2
                elif env.spot > 0:
                    action = 4
            if action:
                wait = 2
            return action
        return act
    return threshold_policy


# best settings found by tune_threshold.py (on validation days)
TUNED_OD = (1.1, 0.6)
TUNED_SPOT = (0.8, 0.5)

METHODS = {                           # name: (policy, starting servers)
    "Random":               (random_policy, 3),
    "Fixed-5":              (fixed_policy, 5),
    "Fixed-10":             (fixed_policy, 10),
    "Threshold":            (make_threshold(0.7, 0.3), 3),
    "Threshold+Spot":       (make_threshold(0.7, 0.3, True), 3),
    "Threshold tuned":      (make_threshold(*TUNED_OD), 3),
    "Threshold+Spot tuned": (make_threshold(*TUNED_SPOT, use_spot=True), 3),
}


def run_day(env, policy, seed, start_od):
    env.reset(seed=seed, options={"start_od": start_od})
    total, log, done = 0.0, [], False
    while not done:
        _, r, _, done, info = env.step(policy(env))
        total += r
        log.append(info)
    return {"cost": sum(i["cost"] for i in log),
            "carbon": sum(i["carbon_emitted"] for i in log),
            "sla_pct": 100 * np.mean([i["sla_violated"] for i in log]),
            "delay": np.mean([i["delay"] for i in log]),
            "scaling_ops": sum(i["switched"] for i in log),
            "dropped": sum(i["dropped"] for i in log),
            "invalid": sum(i["invalid"] for i in log),
            "interrupted": sum(i["interrupted"] for i in log),
            "spot_share": 100 * sum(i["spot"] for i in log)
                          / sum(i["spot"] + i["od"] for i in log),
            "reward": total}


def evaluate(make, start_od, seeds=TEST_SEEDS, **env_settings):
    env = AutoscaleEnv(**env_settings)
    days = [run_day(env, make(s), s, start_od) for s in seeds]
    return {k: (np.mean([d[k] for d in days]), np.std([d[k] for d in days]))
            for k in days[0]}


HEADER = (f"{'method':22} {'cost':>6} {'carbon':>7} {'SLA %':>6} {'ops':>5} "
          f"{'spot %':>7} {'reward':>8}")


def show(name, m):
    print(f"{name:22} {m['cost'][0]:6.0f} {m['carbon'][0]:7.0f} {m['sla_pct'][0]:6.1f} "
          f"{m['scaling_ops'][0]:5.0f} {m['spot_share'][0]:7.1f} {m['reward'][0]:8.1f}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = []
    print(HEADER)
    for name, (make, start) in METHODS.items():
        m = evaluate(make, start)
        show(name, m)
        row = {"method": name}
        for k, (mean, std) in m.items():
            row[k], row[k + "_std"] = round(float(mean), 3), round(float(std), 3)
        rows.append(row)
    with open("results/baselines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved results/baselines.csv")