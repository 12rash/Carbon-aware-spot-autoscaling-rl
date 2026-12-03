import numpy as np
import gymnasium as gym
from gymnasium import spaces


def make_traffic(rng, spike_prob=0.005, T=288):
    hours = np.arange(T) * 5 / 60
    base = 500 + 300 * np.sin(2 * np.pi * (hours - 8) / 24)   # daily wave
    load = base * rng.lognormal(0, 0.1, size=T)               # noise
    spike_left, mult = 0, 1.0
    for t in range(T):                                        # spikes
        if spike_left == 0 and rng.random() < spike_prob:
            spike_left, mult = 6, rng.uniform(1.5, 2.0)
        if spike_left > 0:
            load[t] *= mult
            spike_left -= 1
    return np.clip(load, 50, 1400)


class AutoscaleEnv(gym.Env):
    """Phase 2: on-demand servers and reward. Spot and carbon come later.

    Order inside step(): 1 apply action, 2 advance boot timers,
    3 (spot interruptions, later), 4 new load, 5 serve and backlog.
    """
    T, CAP, MAX_OD, BOOT, BACKLOG_CAP = 288, 100, 10, 2, 1000
    W_COST, W_SLA, W_SWITCH = 1.0, 5.0, 0.1     # reward weights

    def __init__(self, spike_prob=0.005):
        super().__init__()
        self.spike_prob = spike_prob
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(-1.0, 2.0, shape=(12,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # whole day made up front, so actions cannot change the traffic
        self.load = make_traffic(self.np_random, self.spike_prob, self.T + 1)
        start_od = (options or {}).get("start_od", 3)
        self.t, self.od, self.boot_od, self.backlog = 0, start_od, [], 0.0
        return self._obs(), {}

    def _apply(self, action):
        """Return True if the action was invalid."""
        if action == 0:
            return False
        if action == 1 and self.od + len(self.boot_od) < self.MAX_OD:
            self.boot_od.append(self.BOOT)
            return False
        if action == 2:
            if self.boot_od:          # cancel a booting server first
                self.boot_od.pop()
                return False
            if self.od > 1:           # always keep 1 running
                self.od -= 1
                return False
        return True                   # at a limit, or spot (not built yet)

    def step(self, action):
        action = int(action)
        invalid = self._apply(action)

        self.od += sum(1 for b in self.boot_od if b == 0)
        self.boot_od = [b - 1 for b in self.boot_od if b > 0]

        self.t += 1
        load = self.load[self.t]
        capacity = self.CAP * self.od
        waiting = max(0.0, self.backlog + load - capacity)
        dropped = max(0.0, waiting - self.BACKLOG_CAP)
        self.backlog = min(waiting, self.BACKLOG_CAP)

        # reward: every term scaled to about 0-1, then weighted
        cost = 1.0 * (self.od + len(self.boot_od))    # booting is charged too
        cost_n = cost / 15
        sla_n = min(1.0, max(0.0, self.backlog - 200) / 800)
        switch = 1.0 if (action != 0 and not invalid) else 0.0
        reward = -float(self.W_COST * cost_n + self.W_SLA * sla_n
                        + self.W_SWITCH * switch)

        info = {"load": load, "capacity": capacity, "backlog": self.backlog,
                "od": self.od, "booting": len(self.boot_od), "dropped": dropped,
                "delay": self.backlog / max(capacity, 1),
                "sla_violated": self.backlog > 200, "invalid": invalid,
                "cost": cost, "switched": switch}
        return self._obs(), reward, False, self.t >= self.T, info

    def _obs(self):
        load = self.load[self.t]
        prev = self.load[max(self.t - 1, 0)]
        capacity = self.CAP * self.od
        angle = 2 * np.pi * (self.t * 5 / 60) / 24
        return np.array([
            load / 1000, (load - prev) / 1000, self.backlog / 1000,
            min(load / max(capacity, 1), 2) / 2,
            self.od / 10, 0.0, len(self.boot_od) / 10,
            0.0, 0.0,                 # spot price, carbon (phase 4)
            np.sin(angle), np.cos(angle),
            self.boot_od.count(0) / 10,
        ], dtype=np.float32)