"""
Radar animation: target detected at 45°, 1km.
Maneuvers 5 times (±3° bearing, ±30m range).
Label: "ВИЯВЛЕНО КЛАС: КАРГОВЩІК"
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, FFMpegWriter
from pathlib import Path

OUT = Path(__file__).parent / "plots" / "radar_target.mp4"

# ── Radar params ──────────────────────────────────────────────
BG      = "#0a0a1a"
GREEN   = "#00ff88"
DIM     = "#004422"
AMBER   = "#ffaa00"
WHITE   = "#e0e0ff"
RED     = "#ff4455"

FPS      = 30
DURATION = 12          # seconds
N_FRAMES = FPS * DURATION

MAX_R    = 1500        # display radius in metres
SWEEP_RPM = 12         # rotations per minute → 5° per frame @30fps

# Target manoeuvre: start at 45°/1000m, one manoeuvre to 60°/1100m
WAYPOINTS = [
    (45.0, 1000),
    (60.0, 1100),
]
WP_TIMES = np.linspace(0, DURATION, len(WAYPOINTS))


def interp_target(t):
    brg = np.interp(t, WP_TIMES, [w[0] for w in WAYPOINTS])
    rng = np.interp(t, WP_TIMES, [w[1] for w in WAYPOINTS])
    return brg, rng


def polar_to_xy(brg_deg, rng_m, scale):
    """Bearing (clockwise from north) → display (x right, y up)."""
    rad = np.radians(brg_deg)
    x = rng_m * np.sin(rad) * scale
    y = rng_m * np.cos(rad) * scale
    return x, y


# ── Figure setup ─────────────────────────────────────────────
fig = plt.figure(figsize=(8, 8), facecolor=BG)
ax  = fig.add_axes([0.05, 0.10, 0.90, 0.85])
ax.set_facecolor(BG)
ax.set_aspect("equal")
ax.set_xlim(-1.15, 1.15)
ax.set_ylim(-1.15, 1.15)
ax.axis("off")

SCALE = 1.0 / MAX_R   # normalise metres → unit circle

# Range rings
for r_m in [500, 1000, 1500]:
    r = r_m * SCALE
    circle = plt.Circle((0, 0), r, color=DIM, fill=False, lw=0.8)
    ax.add_patch(circle)
    ax.text(0.02, r + 0.02, f"{r_m}m", color=DIM, fontsize=7,
            ha="left", va="bottom", fontfamily="monospace")

# Bearing ticks (every 30°)
for deg in range(0, 360, 30):
    rad = np.radians(deg)
    x1, y1 = np.sin(rad) * 0.97, np.cos(rad) * 0.97
    x2, y2 = np.sin(rad) * 1.02, np.cos(rad) * 1.02
    ax.plot([x1, x2], [y1, y2], color=DIM, lw=0.8)
    ax.text(np.sin(rad) * 1.09, np.cos(rad) * 1.09,
            f"{deg}°", color=DIM, fontsize=7, ha="center", va="center",
            fontfamily="monospace")

# Cross-hairs
ax.plot([-1, 1], [0, 0], color=DIM, lw=0.5)
ax.plot([0, 0], [-1, 1], color=DIM, lw=0.5)

# Outer ring
outer = plt.Circle((0, 0), 1.0, color=GREEN, fill=False, lw=1.5, alpha=0.4)
ax.add_patch(outer)

# Sweep line
sweep_line, = ax.plot([], [], color=GREEN, lw=2, alpha=0.85)

# Sweep glow (trailing fade — 3 lines)
trail_lines = [ax.plot([], [], color=GREEN, lw=2,
                        alpha=0.25 - 0.07 * i)[0] for i in range(3)]

# Target blip
blip, = ax.plot([], [], "o", color=RED, ms=8, zorder=10)
blip_ring, = ax.plot([], [], "o", color=RED, ms=18, zorder=9,
                     markerfacecolor="none", markeredgewidth=1.5, alpha=0.5)

# Info box
info_brg  = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                    color=AMBER, fontsize=11, va="top", fontfamily="monospace",
                    fontweight="bold")
info_rng  = ax.text(0.02, 0.92, "", transform=ax.transAxes,
                    color=AMBER, fontsize=11, va="top", fontfamily="monospace",
                    fontweight="bold")

# Bottom label
fig.text(0.5, 0.03,
         "TARGET DETECTED  |  CLASS: CARGO SHIP",
         ha="center", va="center",
         color=RED, fontsize=14, fontweight="bold",
         fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a0005",
                   edgecolor=RED, lw=1.5, alpha=0.85))

# Title
ax.set_title("HYDROACOUSTIC SYSTEM  |  RADAR", color=GREEN,
             fontsize=12, fontweight="bold", fontfamily="monospace", pad=8)

# ── Animation ────────────────────────────────────────────────
sweep_deg = [0.0]   # mutable state

def init():
    sweep_line.set_data([], [])
    blip.set_data([], [])
    blip_ring.set_data([], [])
    for tl in trail_lines:
        tl.set_data([], [])
    info_brg.set_text("")
    info_rng.set_text("")
    return [sweep_line, blip, blip_ring, info_brg, info_rng] + trail_lines


def update(frame):
    t = frame / FPS

    # Sweep angle (deg, clockwise from north)
    delta = 360 * SWEEP_RPM / 60 / FPS
    sweep_deg[0] = (sweep_deg[0] + delta) % 360
    sd = sweep_deg[0]

    def sweep_xy(angle_deg, length=1.0):
        r = np.radians(angle_deg)
        return [0, np.sin(r) * length], [0, np.cos(r) * length]

    sweep_line.set_data(*sweep_xy(sd))
    for i, tl in enumerate(trail_lines):
        tl.set_data(*sweep_xy((sd - (i + 1) * delta * 4) % 360))

    # Target position
    brg, rng = interp_target(t)
    tx, ty = polar_to_xy(brg, rng, SCALE)

    # Show blip only when sweep passes bearing (within ±8°)
    angle_diff = abs(((sd - brg) + 180) % 360 - 180)
    visible = angle_diff < 8

    if visible:
        blip.set_data([tx], [ty])
        blip_ring.set_data([tx], [ty])
    else:
        # Keep dim ghost
        blip.set_data([tx], [ty])
        blip.set_alpha(0.25)
        blip_ring.set_data([], [])

    if visible:
        blip.set_alpha(1.0)

    info_brg.set_text(f"BRG  {brg:06.2f}°")
    info_rng.set_text(f"RNG  {rng:>7.0f} m")

    return [sweep_line, blip, blip_ring, info_brg, info_rng] + trail_lines


anim = FuncAnimation(fig, update, frames=N_FRAMES,
                     init_func=init, blit=True, interval=1000 / FPS)

writer = FFMpegWriter(fps=FPS, bitrate=2000,
                      metadata={"title": "Radar Demo"})

print("Rendering…")
anim.save(str(OUT), writer=writer, dpi=150, savefig_kwargs={"facecolor": BG})
plt.close(fig)
print(f"Saved → {OUT}")
