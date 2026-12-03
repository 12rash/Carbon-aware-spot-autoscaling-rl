from baselines import evaluate, fixed_policy


def flip_policy(seed):
    step = 0

    def act(env):
        nonlocal step
        step += 1
        return 1 if step % 2 else 2   # add, remove, add, remove ...
    return act


for name, make, start in [("hold 1 server", fixed_policy, 1),
                          ("hold 5 servers", fixed_policy, 5),
                          ("hold 8 servers", fixed_policy, 8),
                          ("hold 10 servers", fixed_policy, 10),
                          ("flip every step (from 8)", flip_policy, 8)]:
    print(f"{name:26} reward {evaluate(make, start)['reward'][0]:8.1f}")