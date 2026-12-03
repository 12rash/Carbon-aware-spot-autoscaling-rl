
import numpy as np
from stable_baselines3 import DQN, PPO
from autoscale_env import AutoscaleEnv

SEEDS = range(1000, 1020)


def run(model, signal, value):
    servers, spot, sla = [], [], []
    for seed in SEEDS:
        env = AutoscaleEnv()
        env.reset(seed=seed)
        getattr(env, signal)[:] = value          # hold this signal fixed all day
        obs, done = env._obs(), False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, info = env.step(action)
            servers.append(info["od"] + info["spot"])
            spot.append(info["spot"])
            sla.append(info["sla_violated"])
    return np.mean(servers), 100 * np.sum(spot) / np.sum(servers), 100 * np.mean(sla)


for name, cls in (("ppo", PPO), ("dqn", DQN)):
    model = cls.load(f"models/{name}_best", device="cpu")
    print(f"\n{name.upper():24s}{'servers':>9s}{'spot %':>9s}{'SLA %':>8s}")
    for label, signal, value in (("carbon low  (0.20)", "carbon", 0.20),
                                 ("carbon high (0.55)", "carbon", 0.55),
                                 ("spot cheap  (0.33)", "price", 0.33),
                                 ("spot costly (0.47)", "price", 0.47)):
        s, p, v = run(model, signal, value)
        print(f"{label:24s}{s:9.2f}{p:9.1f}{v:8.1f}")