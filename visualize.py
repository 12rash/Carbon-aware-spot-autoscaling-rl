import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyBboxPatch
from autoscale_env import AutoscaleEnv

DAYS = 3          # how many days to play
SEED = 42         # first day; later days use 43, 44, ...


def simple_rule(env):
    """Stand-in until we have the RL agent."""
    busy = env.load[env.t] / (100 * (env.od + len(env.boot_od)))
    if busy > 0.8:
        return 1
    if busy < 0.5:
        return 2
    return 0


env = AutoscaleEnv()
env.reset(seed=SEED)
day, paused = 1, False
hours, load, cap, backlog = [], [], [], []
breaches = 0

plt.style.use("dark_background")
plt.rcParams["keymap.save"] = []      # free the S key for spikes
fig = plt.figure(figsize=(12, 8))
grid = fig.add_gridspec(4, 1, height_ratios=[0.5, 2.2, 1.2, 1], hspace=0.45)
top, a1, a2, a3 = [fig.add_subplot(grid[i]) for i in range(4)]

# header cards
top.axis("off")
cards = []
for i, name in enumerate(["DAY / TIME", "LOAD", "SERVERS", "BACKLOG", "SLA BREACH"]):
    x = i * 0.205
    top.add_patch(FancyBboxPatch((x, 0), 0.17, 1, boxstyle="round,pad=0.005",
                                 fc="#1f2937", ec="#374151", transform=top.transAxes))
    top.text(x + 0.085, 0.75, name, ha="center", fontsize=9, color="#9ca3af")
    cards.append(top.text(x + 0.085, 0.2, "", ha="center", fontsize=14, weight="bold"))

a1.set_title("Traffic vs capacity")
load_line, = a1.plot([], [], color="#38bdf8", label="load")
cap_line, = a1.step([], [], color="#f59e0b", lw=2, label="capacity")
a1.set_xlim(0, 24)
a1.set_ylim(0, 1500)
a1.legend(loc="upper left")

a2.set_title("Waiting work (backlog)")
back_line, = a2.plot([], [], color="#f87171")
a2.axhline(200, ls="--", color="#9ca3af", lw=1)
a2.text(23.8, 230, "SLA limit", ha="right", fontsize=8, color="#9ca3af")
a2.set_xlim(0, 24)
a2.set_ylim(0, 1100)

a3.set_title("Server rack (green = running, orange = booting)")
a3.set_xlim(0, 10)
a3.set_ylim(0, 1)
a3.axis("off")
racks = []
for n in range(10):
    box = FancyBboxPatch((n + 0.12, 0.08), 0.76, 0.84, boxstyle="round,pad=0.02",
                         fc="#374151", ec="none")
    a3.add_patch(box)
    a3.text(n + 0.5, 0.5, f"S{n + 1}", ha="center", va="center", fontsize=10)
    racks.append(box)

fig.text(0.5, 0.02, "SPACE = pause / play      S = inject a traffic spike",
         ha="center", color="#9ca3af")
fills = []


def update(_):
    global day, breaches
    if env.t >= env.T:                     # day finished
        if day >= DAYS:
            anim.event_source.stop()
            return
        day += 1
        env.reset(seed=SEED + day - 1)
        for series in (hours, load, cap, backlog):
            series.clear()
        breaches = 0

    info = env.step(simple_rule(env))[4]
    hours.append(env.t * 5 / 60)
    load.append(info["load"])
    cap.append(info["capacity"])
    backlog.append(info["backlog"])
    breaches += info["sla_violated"]

    load_line.set_data(hours, load)
    cap_line.set_data(hours, cap)
    back_line.set_data(hours, backlog)
    for f in fills:
        f.remove()
    fills.clear()
    fills.append(a1.fill_between(hours, load, color="#38bdf8", alpha=0.25))
    fills.append(a2.fill_between(hours, backlog, color="#f87171", alpha=0.3))

    for n, box in enumerate(racks):
        if n < info["od"]:
            box.set_facecolor("#16a34a")
        elif n < info["od"] + info["booting"]:
            box.set_facecolor("#ea580c")
        else:
            box.set_facecolor("#374151")

    minutes = env.t * 5
    cards[0].set_text(f"{day}  |  {minutes // 60:02d}:{minutes % 60:02d}")
    cards[1].set_text(f"{info['load']:.0f}")
    cards[2].set_text(f"{info['od']} + {info['booting']} booting")
    cards[3].set_text(f"{info['backlog']:.0f}")
    cards[4].set_text(f"{100 * breaches / env.t:.1f}%")
    bad = info["sla_violated"]
    cards[3].set_color("#f87171" if bad else "white")


def on_key(event):
    global paused
    if event.key == " ":
        paused = not paused
        anim.pause() if paused else anim.resume()
    elif event.key == "s":
        i, j = env.t + 1, env.t + 7        # next 30 minutes
        env.load[i:j] = np.clip(env.load[i:j] * 1.8, 50, 1400)


fig.canvas.mpl_connect("key_press_event", on_key)
anim = FuncAnimation(fig, update, interval=30, cache_frame_data=False)
plt.show()