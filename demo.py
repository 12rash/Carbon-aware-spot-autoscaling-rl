
import sys
import matplotlib

ALGO = sys.argv[1] if len(sys.argv) > 1 else "ppo"
SAVE_GIF = "gif" in sys.argv
if SAVE_GIF:
    matplotlib.use("Agg")

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from stable_baselines3 import DQN, PPO
from autoscale_env import AutoscaleEnv
from baselines import METHODS

SEED = 1000          # which day to show
INTERVAL = 100       # milliseconds between screen updates
SPEEDS = [1, 2, 4, 8]   # simulation steps per update (UP / DOWN keys)
NAMES = ["Do nothing", "Add on-demand", "Remove on-demand", "Add spot", "Remove spot"]
GREEN, BLUE, ORANGE, GRAY = "#16a34a", "#2563eb", "#ea580c", "#374151"

model = {"dqn": DQN, "ppo": PPO}[ALGO].load(f"models/{ALGO}_best", device="cpu")
env = AutoscaleEnv()
obs, _ = env.reset(seed=SEED)

paused = not SAVE_GIF            # live demo starts paused
manual = None                    # your action, if you pressed 1-4
speed = 0                        # position in SPEEDS
note, note_left = "", 0          # message that stays for a few steps
hours, load, cap, backlog, history = [], [], [], [], []
carbons, prices = [], []
totals = {"cost": 0.0, "breach": 0, "lost": 0, "co2": 0.0, "saved": 0.0,
          "spot": 0, "all": 0}


def preferences(observation):
    """Bar lengths for the 5 actions, taken from the model itself."""
    x, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        if ALGO == "ppo":        # real probabilities
            return model.policy.get_distribution(x).distribution.probs[0].numpy()
        q = model.q_net(x)[0].numpy()      # DQN: scaled action values
    return (q - q.min()) / max(q.max() - q.min(), 1e-9)


plt.style.use("dark_background")
for key in ("keymap.save", "keymap.forward"):
    plt.rcParams[key] = []
fig = plt.figure(figsize=(13, 8.4))
grid = fig.add_gridspec(5, 2, width_ratios=[2.2, 1], height_ratios=[0.4, 1.4, 0.8, 0.8, 0.7],
                        hspace=0.75, wspace=0.22, top=0.97, bottom=0.06)
banner_ax = fig.add_subplot(grid[0, :])
a_load = fig.add_subplot(grid[1, 0])
a_back = fig.add_subplot(grid[2, 0])
a_green = fig.add_subplot(grid[3, 0])
a_rack = fig.add_subplot(grid[4, 0])
a_pref = fig.add_subplot(grid[1, 1])
a_text = fig.add_subplot(grid[2:, 1])

banner_ax.axis("off")
banner = banner_ax.text(0.5, 0.5, "Press SPACE to start", ha="center", va="center",
                        fontsize=18, weight="bold",
                        bbox=dict(boxstyle="round,pad=0.5", fc="#1f2937", ec="#4b5563"))

a_load.set_title("Traffic vs capacity")
load_line, = a_load.plot([], [], color="#38bdf8", label="load")
cap_line, = a_load.step([], [], color="#f59e0b", lw=2, label="capacity")
a_load.set_xlim(0, 24)
a_load.set_ylim(0, 1600)
a_load.legend(loc="upper left")

a_back.set_title("Backlog (dashed line = SLA limit)")
back_line, = a_back.plot([], [], color="#f87171")
a_back.axhline(200, ls="--", color="#9ca3af", lw=1)
a_back.set_xlim(0, 24)
a_back.set_ylim(0, 1100)

a_green.set_title("Carbon intensity and spot price  (on-demand price = 1.0)")
carbon_line, = a_green.plot([], [], color="#4ade80", label="carbon")
price_line, = a_green.plot([], [], color="#c084fc", label="spot price")
a_green.set_xlim(0, 24)
a_green.set_ylim(0, 0.8)
a_green.legend(loc="lower left", ncol=2, fontsize=8)

a_rack.set_title("Servers:  green = on-demand,  blue = spot,  orange = booting")
a_rack.set_xlim(0, 15)
a_rack.set_ylim(0, 1)
a_rack.axis("off")
boxes = [a_rack.add_patch(Rectangle((i + 0.08, 0.1), 0.84, 0.8, fc=GRAY)) for i in range(15)]

a_pref.set_title("PPO: chance of each action" if ALGO == "ppo"
                 else "DQN: action values (longer = better)", fontsize=11)
bars = a_pref.barh(range(5), [0] * 5, color=GRAY)
a_pref.set_yticks(range(5), NAMES, fontsize=9)
a_pref.invert_yaxis()
a_pref.set_xlim(0, 1)

a_text.axis("off")
panel = a_text.text(0, 1, "", va="top", family="monospace", fontsize=10)
fig.text(0.5, 0.015, "SPACE play/pause   RIGHT step   UP/DOWN speed   J jump 2h   R restart   "
         "S spike   I interrupt   1-4 your action", ha="center", color="#9ca3af")


def conclusion():
    """End of day: compare this run with two non-RL methods on the same traffic."""
    def change(new, old):
        pct = 100 * (old - new) / old
        return f"{abs(pct):.0f}% {'lower' if pct >= 0 else 'higher'}"

    delays = 100 * totals["breach"] / env.T
    lines = [f"DAY DONE.  {ALGO.upper()}: cost {totals['cost']:.0f},  "
             f"carbon {totals['co2']:.0f},  delays {delays:.1f}%"]
    for label, name in (("10 servers always on", "Fixed-10"),
                        ("rule with spot", "Threshold+Spot tuned")):
        make, start = METHODS[name]
        other, policy = AutoscaleEnv(), make(SEED)
        other.reset(seed=SEED, options={"start_od": start})
        other.load[:] = env.load                 # same traffic, spikes included
        cost, co2, breach, done = 0.0, 0.0, 0, False
        while not done:
            _, _, _, done, info = other.step(policy(other))
            cost += info["cost"]
            co2 += info["carbon_emitted"]
            breach += info["sla_violated"]
        lines.append(f"vs {label}:  cost {change(totals['cost'], cost)},  "
                     f"carbon {change(totals['co2'], co2)}  "
                     f"(its delays {100 * breach / env.T:.1f}%)")
    return "\n".join(lines)


def advance():
    global obs, manual, note_left
    if env.t >= env.T:
        return
    clock = f"{env.t * 5 // 60:02d}:{env.t * 5 % 60:02d}"
    pref = preferences(obs)
    if manual is None:
        action = int(model.predict(obs, deterministic=True)[0])
        who = ALGO.upper()
    else:
        action, who, manual = manual, "YOU", None
    obs, _, _, _, info = env.step(action)

    text = f"{clock}   {who} chose:  {NAMES[action]}"
    if info["invalid"]:
        text += "  (not possible, nothing happens)"
    if info["interrupted"]:
        text += f"   |  {info['interrupted']} spot server LOST"
    if note_left > 0:
        text += f"\n{note}"
        note_left -= 1
    banner.set_text(text)
    banner.set_color("#f87171" if info["interrupted"] else "white")

    for i, (bar, value) in enumerate(zip(bars, pref)):
        bar.set_width(value)
        bar.set_color("#facc15" if i == action else GRAY)

    hours.append(env.t * 5 / 60)
    load.append(info["load"])
    cap.append(info["capacity"])
    backlog.append(info["backlog"])
    load_line.set_data(hours, load)
    cap_line.set_data(hours, cap)
    back_line.set_data(hours, backlog)

    colours = [GREEN] * env.od + [BLUE] * env.spot + [ORANGE] * info["booting"]
    for i, box in enumerate(boxes):
        box.set_facecolor(colours[i] if i < len(colours) else GRAY)

    totals["cost"] += info["cost"]
    totals["breach"] += info["sla_violated"]
    totals["lost"] += info["interrupted"]
    totals["co2"] += info["carbon_emitted"]
    # a spot server costs spot_price instead of 1.0 for an on-demand one
    totals["saved"] += (1 - info["spot_price"]) * (env.spot + len(env.boot_spot))
    totals["spot"] += env.spot
    totals["all"] += env.od + env.spot
    carbons.append(info["carbon"])
    prices.append(info["spot_price"])
    carbon_line.set_data(hours, carbons)
    price_line.set_data(hours, prices)
    if action != 0 and not info["invalid"]:
        history.append(f"{clock}  {NAMES[action]}  ({who})")
    panel.set_text(
        f"On-demand running : {env.od}\n"
        f"Spot running      : {env.spot}\n"
        f"Booting           : {info['booting']}\n\n"
        "SPOT\n"
        f"Spot price now    : {info['spot_price']:.2f}\n"
        f"Spot share so far : {100 * totals['spot'] / max(totals['all'], 1):.0f}%\n"
        f"Saved by spot     : {totals['saved']:.0f}\n"
        f"Spot servers lost : {totals['lost']}\n\n"
        "CARBON\n"
        f"Intensity now     : {info['carbon']:.2f}\n"
        f"Emitted so far    : {totals['co2']:.0f}\n\n"
        f"Cost so far       : {totals['cost']:.0f}\n"
        f"SLA breaches      : {100 * totals['breach'] / env.t:.1f}%\n\n"
        "Last scaling actions\n" + "\n".join(history[-5:]))
    if env.t == env.T:                       # day finished
        banner.set_fontsize(12)
        banner.set_color("#facc15")
        banner.set_text(conclusion())


def show_note(message):
    """Keep a message under the banner for the next few steps."""
    global note, note_left
    note, note_left = message, 8
    banner.set_text(message)


def restart():
    global obs, manual, note_left, paused
    obs, _ = env.reset(seed=SEED)
    manual, note_left, paused = None, 0, True
    for series in (hours, load, cap, backlog, history, carbons, prices):
        series.clear()
    totals.update(dict.fromkeys(totals, 0))
    for line in (load_line, cap_line, back_line, carbon_line, price_line):
        line.set_data([], [])
    for box in boxes:
        box.set_facecolor(GRAY)
    for bar in bars:
        bar.set_width(0)
    panel.set_text("")
    banner.set_color("white")
    banner.set_fontsize(18)
    banner.set_text("Restarted. Press SPACE to start")


def tick():
    """Timer: only redraw when something changed, so keys stay responsive."""
    if paused or env.t >= env.T:
        return
    for _ in range(SPEEDS[speed]):
        advance()
    fig.canvas.draw_idle()


def on_key(event):
    global paused, manual, speed
    if event.key == " ":
        paused = not paused
    elif event.key == "right" and paused:
        advance()
    elif event.key in ("1", "2", "3", "4"):      # your own action, one step
        manual = int(event.key)
        advance()
    elif event.key == "up":
        speed = min(speed + 1, len(SPEEDS) - 1)
        show_note(f"Speed x{SPEEDS[speed]}")
    elif event.key == "down":
        speed = max(speed - 1, 0)
        show_note(f"Speed x{SPEEDS[speed]}")
    elif event.key == "j":                       # jump 2 hours ahead
        for _ in range(24):
            advance()
    elif event.key == "r":
        restart()
    elif event.key == "s":                       # spike for the next 30 minutes
        i, j = env.t + 1, env.t + 7
        env.load[i:j] = np.clip(env.load[i:j] * 1.8, 50, 1400)
        show_note("Traffic spike injected")
    elif event.key == "i" and env.spot > 0:      # lose a spot server next step
        env.luck[env.t, 0] = 0.0
        show_note("Spot interruption forced")
    fig.canvas.draw_idle()


if SAVE_GIF:
    anim = FuncAnimation(fig, lambda _: advance(), frames=env.T, init_func=lambda: [])
    print("saving, this takes a few minutes ...")
    anim.save(f"demo_{ALGO}.gif", writer="pillow", fps=8, dpi=60)
    print(f"saved demo_{ALGO}.gif")
else:
    fig.canvas.mpl_connect("key_press_event", on_key)
    timer = fig.canvas.new_timer(interval=INTERVAL)
    timer.add_callback(tick)
    timer.start()
    plt.show()