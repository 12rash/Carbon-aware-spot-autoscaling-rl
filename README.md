# Cost- and Carbon-Aware Cloud Autoscaling with Spot Instances (DQN vs PPO)

A reinforcement learning project. An agent runs a simulated cloud service and, every 5 minutes, decides whether to add or remove **on-demand** servers (reliable, price 1.0) or **spot** servers (cheaper, but they can be interrupted). It aims for **low cost, low carbon emissions and few delays**.

Two deep RL agents (DQN and PPO, Stable-Baselines3) are compared with simple rule-based policies on unseen days, including stress tests.

> All data is simulated. Cost and carbon are in relative simulation units, not rupees or grams of CO2.

![Architecture](docs/architecture.png)

## How it works

- **Environment** (`autoscale_env.py`): a custom Gymnasium environment. One episode is one day (288 steps of 5 minutes).
- **Data** is generated at the start of each day from a seed (same seed = same day):
  - traffic: daily sine wave, log-normal noise and random spikes
  - spot price: random walk pulled back to 0.40 (range 0.30 to 0.55)
  - carbon intensity: lowest around 13:00
  - spot interruptions: each running spot server is lost with probability 0.02 per step
- **State** (13 numbers): load, load change, backlog, utilisation, on-demand / spot / booting servers, spot price, carbon, time of day (sine and cosine), servers arriving, booting spot servers.
- **Actions** (5): do nothing, add on-demand, remove on-demand, add spot, remove spot. New servers take 2 steps to boot.
- **Reward** per step:

```
r = -( 1.0*cost/15 + 0.5*carbon/(15*0.6) + 5.0*SLA + 0.1*switch )
```

  where SLA is how far the backlog is above 200 (scaled 0 to 1) and switch is 1 for a valid add or remove.

## Methods compared

Random, Fixed-5, Fixed-10, Threshold, Threshold+Spot, Threshold tuned, Threshold+Spot tuned (thresholds tuned on validation days), **DQN** and **PPO** (300,000 training steps each, best model chosen on validation days 500 to 519).

## Results

Mean over 20 unseen days per test set (reward closer to 0 is better; SLA % = share of time steps with backlog above 200).

**Normal days (seeds 1000 to 1019)**

| Method | Reward | SLA % | Cost | Carbon |
|---|---:|---:|---:|---:|
| **PPO** | **-135.7** | 2.8 | 986 | 838 |
| DQN | -144.6 | 6.4 | 912 | 784 |
| Threshold+Spot tuned | -162.7 | 4.8 | 1089 | 865 |
| Threshold+Spot | -173.0 | 1.4 | 1511 | 1036 |
| Threshold tuned | -185.5 | 3.9 | 1775 | 775 |
| Threshold | -230.7 | 1.4 | 2362 | 1069 |
| Fixed-10 | -280.4 | 1.4 | 2880 | 1360 |
| Random | -648.3 | 38.7 | 1685 | 879 |
| Fixed-5 | -852.1 | 54.2 | 1440 | 680 |

**Stress tests (best reward)**

| Test set | PPO | DQN | Best rule |
|---|---:|---:|---:|
| Spike-heavy (spike probability 0.02) | **-189.9** | -208.3 | -205.0 (Threshold+Spot) |
| Unstable spot (interruption probability 0.06) | **-182.3** | -263.3 | -194.7 (Threshold tuned) |

On normal days PPO is about 9% cheaper than the best rule with 3% less carbon, and 66% cheaper than keeping 10 servers always on (38% less carbon). Full tables are in `results/comparison.csv`.

## Limitations

- Everything is simulated; real traces would be needed for real conclusions.
- Carbon awareness is weak: requests cannot be postponed to greener hours, and spot and on-demand servers emit the same carbon here.
- The agents often choose impossible actions (for example removing the last on-demand server), which simply do nothing. Action masking would fix this.
- On the stress tests PPO has the best reward but more delays than the best rule.
- One training seed only.

## Files

| File | Purpose |
|---|---|
| `autoscale_env.py` | Data generation and the Gymnasium environment |
| `baselines.py` | Rule-based policies, metrics and evaluation helpers |
| `tune_threshold.py` | Finds the best thresholds on validation days |
| `train.py` | Trains DQN or PPO and saves the best model |
| `evaluate.py` | Tests all methods on three test sets, writes `results/comparison.csv` |
| `demo.py` | Live demo of one day |
| `checks.py`, `reward_checks.py` | Tests of the environment and the reward |
| `probe.py` | Checks whether the agents react to carbon and spot price |
| `visualize.py` | First animated view (simple rule) |
| `autoscale_env_phase3.py` | Earlier on-demand-only version |
| `docs/RL_Project_Explained.pdf` | Full explanation of formulation, data, reward and policies |

## Setup and run

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install gymnasium stable-baselines3 torch numpy matplotlib pillow

python checks.py             # environment tests
python reward_checks.py      # reward sanity check
python tune_threshold.py     # tune rule thresholds
python baselines.py          # rule-based results
python train.py dqn          # train DQN  (about 13 min on CPU)
python train.py ppo          # train PPO  (about 20 min on CPU)
python evaluate.py           # test everything
python probe.py              # carbon / spot-price sensitivity
python demo.py               # live demo (PPO);  python demo.py dqn  for DQN
```

Demo keys: SPACE play/pause, RIGHT one step, UP/DOWN speed, J jump 2 hours, R restart, S traffic spike, I spot interruption, 1 to 4 your own action, Q close. At the end of the day it compares the agent with "10 servers always on" and the tuned spot rule on the same traffic.

## Future work

Flexible jobs that can wait for greener hours, action masking, real workload and carbon data, several training seeds, and multiple agents (for example one per region).