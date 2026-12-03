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


def make_spot_price(rng, T=288):
    price, p = np.empty(T), 0.40
    for t in range(T):
        price[t] = p
        p = float(np.clip(p + 0.05 * (0.40 - p) + rng.normal(0, 0.01), 0.30, 0.55))
    return price


def make_carbon(rng, T=288):
    
    hours = (np.arange(T) * 5 / 60) % 24
    carbon = 0.55 - 0.35 * np.exp(-((hours - 13) / 3) ** 2) + rng.normal(0, 0.01, T)
    return np.clip(carbon, 0.15, 0.60)


class AutoscaleEnv(gym.Env):

    T, CAP, BOOT, BACKLOG_CAP = 288, 100, 2, 1000
    MAX_OD, MAX_SPOT, MAX_TOTAL = 10, 10, 15
    W_COST, W_CARBON, W_SLA, W_SWITCH = 1.0, 0.5, 5.0, 0.1

    def __init__(self, spike_prob=0.005, interrupt_prob=0.02):
        super().__init__()
        self.spike_prob = spike_prob
        self.interrupt_prob = interrupt_prob
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(-1.0, 2.0, shape=(13,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # the whole day is made up front, so actions cannot change it
        n = self.T + 1
        self.load = make_traffic(self.np_random, self.spike_prob, n)
        self.price = make_spot_price(self.np_random, n)
        self.carbon = make_carbon(self.np_random, n)
        self.luck = self.np_random.random((n, self.MAX_SPOT))   # for interruptions

        self.t, self.backlog = 0, 0.0
        self.od = (options or {}).get("start_od", 3)
        self.spot = 0
        self.boot_od, self.boot_spot = [], []
        return self._obs(), {}

    def _total(self):
        return self.od + self.spot + len(self.boot_od) + len(self.boot_spot)

    def _apply(self, action):
        """Return True if the action was invalid."""
        room = self._total() < self.MAX_TOTAL
        if action == 0:
            return False
        if action == 1 and room and self.od + len(self.boot_od) < self.MAX_OD:
            self.boot_od.append(self.BOOT)
            return False
        if action == 2:
            if self.boot_od:                  # cancel a booting server first
                self.boot_od.pop()
                return False
            if self.od > 1:                   # always keep 1 on-demand running
                self.od -= 1
                return False
        if action == 3 and room and self.spot + len(self.boot_spot) < self.MAX_SPOT:
            self.boot_spot.append(self.BOOT)
            return False
        if action == 4:
            if self.boot_spot:
                self.boot_spot.pop()
                return False
            if self.spot > 0:
                self.spot -= 1
                return False
        return True

    def step(self, action):
        action = int(action)
        invalid = self._apply(action)

        # boot timers
        self.od += sum(1 for b in self.boot_od if b == 0)
        self.spot += sum(1 for b in self.boot_spot if b == 0)
        self.boot_od = [b - 1 for b in self.boot_od if b > 0]
        self.boot_spot = [b - 1 for b in self.boot_spot if b > 0]

        # spot interruptions
        interrupted = int((self.luck[self.t, :self.spot] < self.interrupt_prob).sum())
        self.spot -= interrupted

        price, carbon = self.price[self.t], self.carbon[self.t]   # what the agent saw

        # new load, serve, backlog
        self.t += 1
        load = self.load[self.t]
        running = self.od + self.spot
        capacity = self.CAP * running
        waiting = max(0.0, self.backlog + load - capacity)
        dropped = max(0.0, waiting - self.BACKLOG_CAP)
        self.backlog = min(waiting, self.BACKLOG_CAP)

        # reward: every term scaled to about 0-1, then weighted
        cost = (self.od + len(self.boot_od)) + price * (self.spot + len(self.boot_spot))
        emitted = running * carbon
        cost_n = cost / self.MAX_TOTAL
        carbon_n = emitted / (self.MAX_TOTAL * 0.6)
        sla_n = min(1.0, max(0.0, self.backlog - 200) / 800)
        switch = 1.0 if (action != 0 and not invalid) else 0.0
        reward = -float(self.W_COST * cost_n + self.W_CARBON * carbon_n
                        + self.W_SLA * sla_n + self.W_SWITCH * switch)

        info = {"load": load, "capacity": capacity, "backlog": self.backlog,
                "od": self.od, "spot": self.spot,
                "booting": len(self.boot_od) + len(self.boot_spot),
                "cost": float(cost), "carbon_emitted": float(emitted),
                "carbon": float(carbon), "spot_price": float(price),
                "interrupted": interrupted, "dropped": dropped,
                "delay": self.backlog / max(capacity, 1),
                "sla_violated": self.backlog > 200,
                "invalid": invalid, "switched": switch}
        return self._obs(), reward, False, self.t >= self.T, info

    def _obs(self):
        load = self.load[self.t]
        prev = self.load[max(self.t - 1, 0)]
        capacity = self.CAP * (self.od + self.spot)
        angle = 2 * np.pi * (self.t * 5 / 60) / 24
        booting = len(self.boot_od) + len(self.boot_spot)
        arriving = self.boot_od.count(0) + self.boot_spot.count(0)
        return np.array([
            load / 1000, (load - prev) / 1000, self.backlog / 1000,
            min(load / max(capacity, 1), 2) / 2,
            self.od / 10, self.spot / 10, booting / 10,
            self.price[self.t], self.carbon[self.t],
            np.sin(angle), np.cos(angle),
            arriving / 10,                  # servers arriving next step
            len(self.boot_spot) / 10,       # how many of the booting ones are spot
        ], dtype=np.float32)