from baselines import evaluate, make_threshold

VAL_SEEDS = range(500, 520)       # separate from the test days

if __name__ == "__main__":
    for use_spot in (False, True):
        results = []
        for high in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
            for low in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                policy = make_threshold(high, low, use_spot)
                reward = evaluate(policy, 3, VAL_SEEDS)["reward"][0]
                results.append((float(reward), high, low))
        reward, high, low = max(results)
        name = "TUNED_SPOT" if use_spot else "TUNED_OD"
        print(f"{name} = ({high}, {low})    validation reward {reward:.1f}")