import csv, os, sys
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from autoscale_env import AutoscaleEnv
from baselines import evaluate

SEED = 0
VAL_SEEDS = range(500, 520)
NET = dict(net_arch=[64, 64])


def model_policy(model):
    def make(seed):
        return lambda env: int(model.predict(env._obs(), deterministic=True)[0])
    return make


class SaveBest(BaseCallback):
    def __init__(self, name, every=10_000):
        super().__init__()
        self.name, self.every = name, every
        self.best, self.history = -float("inf"), []

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            reward = float(evaluate(model_policy(self.model), 3, VAL_SEEDS)["reward"][0])
            self.history.append((self.num_timesteps, round(reward, 1)))
            if reward > self.best:
                self.best = reward
                self.model.save(f"models/{self.name}_best")
            print(f"{self.name} step {self.num_timesteps:7d}  validation {reward:8.1f}"
                  f"  (best {self.best:.1f})", flush=True)
        return True


def build(name, env):
    if name == "dqn":
        return DQN("MlpPolicy", env, policy_kwargs=NET, learning_rate=1e-3, gamma=0.99,
                   buffer_size=50_000, batch_size=64, learning_starts=5_000,
                   train_freq=4, target_update_interval=1_000,
                   exploration_fraction=0.3, exploration_final_eps=0.05,
                   seed=SEED, device="cpu")
    return PPO("MlpPolicy", env, policy_kwargs=NET, learning_rate=3e-4, gamma=0.99,
               n_steps=2048, batch_size=64, n_epochs=10, clip_range=0.2,
               ent_coef=0.01, seed=SEED, device="cpu")


if __name__ == "__main__":
    name = sys.argv[1]                                  # dqn or ppo
    assert name in ("dqn", "ppo"), "use: python train.py dqn   or   ppo"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300_000
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    torch.set_num_threads(1)

    model = build(name, Monitor(AutoscaleEnv(), f"logs/{name}"))
    callback = SaveBest(name)
    model.learn(total_timesteps=steps, callback=callback)
    model.save(f"models/{name}_final")

    with open(f"logs/{name}_validation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "reward"])
        w.writerows(callback.history)
    print(f"done: models/{name}_best.zip")