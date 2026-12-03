from stable_baselines3.common.env_checker import check_env
from autoscale_env import AutoscaleEnv

check_env(AutoscaleEnv()); print("check_env passed")

env = AutoscaleEnv()
env.action_space.seed(0)
for ep in range(10):
    env.reset(seed=ep)
    done, steps = False, 0
    while not done:
        obs, r, term, done, info = env.step(env.action_space.sample())
        steps += 1
        assert env.observation_space.contains(obs)
        assert 0 <= info["backlog"] <= 1000
        assert 1 <= env.od and env.od + len(env.boot_od) <= 10
        assert 0 <= env.spot and env.spot + len(env.boot_spot) <= 10
        assert env._total() <= 15
    assert steps == 288
print("10 random days passed")

for action in (1, 3):
    env = AutoscaleEnv(interrupt_prob=0.0)
    env.reset(seed=0)
    caps = [env.step(a)[4]["capacity"] for a in (action, 0, 0)]
    assert caps == [300, 300, 400], caps
print("boot delay correct for both server types")

env = AutoscaleEnv(interrupt_prob=1.0)
env.reset(seed=0)
log = [env.step(a)[4] for a in (3, 0, 0)]
assert log[-1]["interrupted"] == 1 and log[-1]["spot"] == 0
print("spot interruption works")

env = AutoscaleEnv()
def day(action):
    env.reset(seed=7)
    return [(i["load"], i["spot_price"], i["carbon"])
            for i in (env.step(action)[4] for _ in range(288))]
assert day(1) == day(3)
print("same seed gives same traffic, price and carbon")