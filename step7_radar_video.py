"""
Step 7 — Acoustic Classifier Radar Demo
30 seconds, 30 FPS, 1920x1080, dark theme.
Radar shows: bearing + distance + class. No full GPS position revealed.
"""

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Circle
from scipy.signal import welch, stft as scipy_stft
from pathlib import Path
import datetime as dt
import csv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

BUOY_LAT, BUOY_LON = 56.163556, 15.562775
SR         = 48000
NPERSEG    = 65536
NOVERLAP   = NPERSEG // 2
SAAB_BPF   = 118.65
KRAKEN_BPF = 187.50
RADAR_RANGE = 1000   # metres display max

FPS        = 30
SPEED_UP   = 130.0   # 65 real minutes → 30s video
CLIP_DUR_S = 21.0
FADE_FRAMES = FPS * 2

DATE      = dt.date(2026, 5, 7)
VID_START = dt.datetime(2026, 5, 7, 15, 10, 0)
VID_END   = dt.datetime(2026, 5, 7, 16, 15, 0)
TOTAL_REAL_S = (VID_END - VID_START).total_seconds()
TOTAL_VID_S  = TOTAL_REAL_S / SPEED_UP
TOTAL_FRAMES = int(TOTAL_VID_S * FPS)

# Track history: how many real-seconds of bearing history to show
TRACK_REAL_S = 120.0

# Dark theme
BG      = "#0a0a1a"
GRID_C  = "#1a1a3a"
TEXT_C  = "#e0e0ff"
SAAB_C  = "#3b82f6"
KRAK_C  = "#22c55e"
NOISE_C = "#4b5563"
BOTH_C  = "#9333ea"


# ---------------------------------------------------------------------------
# AIS helpers
# ---------------------------------------------------------------------------

def load_saab():
    df = pd.read_excel("SAAB timestamps.xlsx")
    df["cest"] = df["time"].apply(
        lambda t: dt.datetime.combine(DATE, t) + dt.timedelta(hours=12))
    return df.sort_values("cest").reset_index(drop=True)

def load_kraken():
    df = pd.read_excel("Kraken timestamps.xlsx")
    corr = dt.timedelta(hours=2, minutes=8, seconds=10)
    df["cest"] = df["Time"] - corr + dt.timedelta(hours=2)
    df["cest"] = df["cest"].apply(lambda x: x.replace(year=2026, month=5, day=7))
    return df.sort_values("cest").reset_index(drop=True)

def bearing_deg(lat2, lon2):
    """Bearing from buoy to target, degrees clockwise from North."""
    dlat = (lat2 - BUOY_LAT) * 111320
    dlon = (lon2 - BUOY_LON) * 111320 * np.cos(np.radians(BUOY_LAT))
    return float(np.degrees(np.arctan2(dlon, dlat)) % 360)

def interp_row(df, ts):
    before = df[df["cest"] <= ts]
    after  = df[df["cest"] >  ts]
    if before.empty and after.empty:
        return None
    if before.empty:
        return after.iloc[0]
    if after.empty:
        return before.iloc[-1]
    r0, r1 = before.iloc[-1], after.iloc[0]
    dt_span = (r1["cest"] - r0["cest"]).total_seconds()
    alpha   = (ts - r0["cest"]).total_seconds() / dt_span if dt_span > 0 else 0
    result  = r0.copy()
    for col in ["lat", "lon", "distance_m", "speed_mps"]:
        result[col] = r0[col] + alpha * (r1[col] - r0[col])
    return result

def vessel_active(df, ts, window_s=120):
    w = dt.timedelta(seconds=window_s)
    return not df[(df["cest"] >= ts - w) & (df["cest"] <= ts + w)].empty

def get_bearing_track(df, ts, real_window_s=TRACK_REAL_S):
    t_from = ts - dt.timedelta(seconds=real_window_s)
    sub = df[(df["cest"] >= t_from) & (df["cest"] <= ts)]
    if sub.empty:
        return []
    return [bearing_deg(r["lat"], r["lon"]) for _, r in sub.iterrows()]


# ---------------------------------------------------------------------------
# Labels & PSD cache
# ---------------------------------------------------------------------------

def load_labels():
    labels = {}
    with open("plots/ais_labels.csv") as f:
        for row in csv.DictReader(f):
            stem = row["clip_filename"].replace(".wav", "")
            clip_start = dt.datetime.strptime(stem[2:], "%Y-%m-%d-%H-%M-%S")
            labels[clip_start] = row["label"]
    return labels

def find_clip_stem(wav_files, ts):
    for path in wav_files:
        cs = dt.datetime.strptime(path.stem[2:], "%Y-%m-%d-%H-%M-%S")
        if cs <= ts < cs + dt.timedelta(seconds=CLIP_DUR_S):
            return path.stem
    return None

def precompute_psd(wav_files):
    cache = {}
    print(f"Pre-computing PSD+STFT ({len(wav_files)} clips)...")
    for i, path in enumerate(wav_files):
        audio, _ = sf.read(path, dtype="float32")
        # Welch
        f, P = welch(audio, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann")
        Pdb  = 10 * np.log10(P + 1e-20)
        mask = (f >= 50) & (f <= 500)
        # STFT spectrogram (lighter nperseg for display)
        f_s, t_s, Zxx = scipy_stft(audio, fs=SR, nperseg=2048, noverlap=1536, window="hann")
        Sdb = 10 * np.log10(np.abs(Zxx) ** 2 + 1e-20)
        smask = (f_s >= 50) & (f_s <= 2000)
        cache[path.stem] = {
            "f_psd": f[mask], "Pdb": Pdb[mask],
            "t_stft": t_s, "f_stft": f_s[smask], "Sdb": Sdb[smask],
        }
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(wav_files)}]")
    print("  Done.")
    return cache

def snr_at(f, Pdb, target_f, tol=0.01, noise_win=30):
    th = target_f * tol
    mp = (f >= target_f - th) & (f <= target_f + th)
    mn = (np.abs(f - target_f) > th) & (f >= target_f - noise_win) & (f <= target_f + noise_win)
    if not mp.any() or not mn.any():
        return 0.0
    return max(float(Pdb[mp].max() - np.median(Pdb[mn])), 0.0)

def confidences(f, Pdb):
    s = snr_at(f, Pdb, SAAB_BPF)
    k = snr_at(f, Pdb, KRAKEN_BPF)
    total = s + k + 5.0
    return s / total, k / total, 5.0 / total


# ---------------------------------------------------------------------------
# Draw functions
# ---------------------------------------------------------------------------

def polar_to_xy(bearing_deg, dist_m):
    """Bearing (0=N, CW) + distance → cartesian for polar plot (N up)."""
    rad = np.radians(90 - bearing_deg)   # math angle, CCW from East
    x = dist_m * np.cos(rad)
    y = dist_m * np.sin(rad)
    return x, y

def draw_radar(ax, ts_str, sweep_deg,
               saab_bearing, saab_dist, saab_track_b, saab_label,
               krak_bearing, krak_dist, krak_track_b, krak_label):
    ax.clear()
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.set_xlim(-RADAR_RANGE * 1.12, RADAR_RANGE * 1.12)
    ax.set_ylim(-RADAR_RANGE * 1.12, RADAR_RANGE * 1.12)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Polar rings
    for r in [250, 500, 750, 1000]:
        circ = Circle((0, 0), r, fill=False, color=GRID_C, lw=0.8)
        ax.add_patch(circ)
        ax.text(r + 18, 10, f"{r}m", color=GRID_C, fontsize=7)

    # Cardinal lines + labels
    for label, ang in [("N", 90), ("E", 0), ("S", 270), ("W", 180)]:
        rad = np.radians(ang)
        ax.plot([0, RADAR_RANGE * np.cos(rad)],
                [0, RADAR_RANGE * np.sin(rad)],
                color=GRID_C, lw=0.5, alpha=0.6)
        ax.text(1.08 * RADAR_RANGE * np.cos(rad),
                1.08 * RADAR_RANGE * np.sin(rad),
                label, color=GRID_C, fontsize=9, ha="center", va="center")

    # Sweep trail
    for d_deg in np.linspace(0, 50, 40):
        a = np.radians(90 - (sweep_deg - d_deg))
        alpha = (1 - d_deg / 50) * 0.45
        ax.plot([0, RADAR_RANGE * np.cos(a)],
                [0, RADAR_RANGE * np.sin(a)],
                color="#00ff88", lw=1.2, alpha=alpha)
    # Sweep line
    sweep_rad = np.radians(90 - sweep_deg)
    ax.plot([0, RADAR_RANGE * np.cos(sweep_rad)],
            [0, RADAR_RANGE * np.sin(sweep_rad)],
            color="#00ff88", lw=2.0, alpha=0.95)

    # Buoy
    ax.plot(0, 0, "o", color="#ffffff", ms=7, zorder=10)
    ax.text(0, -55, "BUOY", color=TEXT_C, fontsize=7, ha="center")

    def draw_target(bearing, dist, track_b, color, name):
        if bearing is None:
            return

        # Bearing direction line — full length, no position revealed
        brad = np.radians(90 - bearing)
        bx   = RADAR_RANGE * np.cos(brad)
        by   = RADAR_RANGE * np.sin(brad)

        # Flash check: sweep within ±8° of bearing
        diff  = abs((sweep_deg - bearing + 180) % 360 - 180)
        flash = diff < 8
        lw    = 3.0 if flash else 1.5
        alpha = 1.0 if flash else 0.7

        # Bearing track (fade of previous bearing directions)
        for j, pb in enumerate(track_b):
            a2 = np.radians(90 - pb)
            fa = 0.08 + 0.3 * j / max(len(track_b), 1)
            ax.plot([0, RADAR_RANGE * np.cos(a2)],
                    [0, RADAR_RANGE * np.sin(a2)],
                    color=color, lw=0.8, alpha=fa)

        # Current bearing line
        ax.plot([0, bx], [0, by], color=color, lw=lw, alpha=alpha, zorder=6)

        # Dot on the bearing line at the correct distance scale
        dot_r = min(dist, RADAR_RANGE)
        dx = dot_r * np.cos(brad)
        dy = dot_r * np.sin(brad)
        ms = 16 if flash else 10
        ax.plot(dx, dy, "o", color=color, ms=ms, zorder=8)
        if flash:
            ax.add_patch(Circle((dx, dy), 35, fill=False,
                                color=color, lw=2, alpha=0.5))

        # Label at end of line
        lx = (RADAR_RANGE * 0.88) * np.cos(brad)
        ly = (RADAR_RANGE * 0.88) * np.sin(brad)
        ax.text(lx, ly, f"{name}\n{bearing:.0f}°  {dist:.0f}m",
                color=color, fontsize=9, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BG,
                          edgecolor=color, alpha=0.85, linewidth=1.2))

    draw_target(saab_bearing, saab_dist, saab_track_b, SAAB_C, "SAAB")
    draw_target(krak_bearing, krak_dist, krak_track_b, KRAK_C, "KRAKEN")

    ax.set_title(f"ACOUSTIC RADAR  ·  {ts_str} CEST",
                 color=TEXT_C, fontsize=12, fontweight="bold", pad=8)


def draw_spectrogram(ax, data):
    ax.clear()
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
    if data is not None:
        t_s, f_s, Sdb = data["t_stft"], data["f_stft"], data["Sdb"]
        vmin = np.percentile(Sdb, 10)
        vmax = np.percentile(Sdb, 99)
        ax.pcolormesh(t_s, f_s / 1000, Sdb, shading="auto",
                      cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)
        ax.axhline(SAAB_BPF / 1000,   color=SAAB_C, lw=1.2, ls="--", alpha=0.8)
        ax.axhline(KRAKEN_BPF / 1000, color=KRAK_C, lw=1.2, ls="--", alpha=0.8)
    ax.set_xlabel("Time (s)", color=TEXT_C, fontsize=7)
    ax.set_ylabel("kHz", color=TEXT_C, fontsize=7)
    ax.set_title("Spectrogram  50Hz–2kHz", color=TEXT_C, fontsize=9)
    ax.tick_params(colors=TEXT_C, labelsize=6)
    ax.grid(color=GRID_C, alpha=0.3, lw=0.4)


def draw_psd(ax, f, Pdb):
    ax.clear()
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
    if f is not None:
        ax.plot(f, Pdb, color="#60a5fa", lw=0.9)
        ax.axvline(SAAB_BPF,   color=SAAB_C, lw=1.5, ls="--",
                   label=f"SAAB BPF {SAAB_BPF} Hz")
        ax.axvline(KRAKEN_BPF, color=KRAK_C, lw=1.5, ls="--",
                   label=f"Kraken BPF {KRAKEN_BPF} Hz")
        vmin = np.percentile(Pdb, 5)
        vmax = np.percentile(Pdb, 99)
        ax.set_ylim(vmin - 5, vmax + 12)
        ax.legend(fontsize=7, loc="upper right",
                  facecolor=BG, edgecolor=GRID_C, labelcolor=TEXT_C)
    ax.set_xlim(50, 500)
    ax.set_xlabel("Frequency (Hz)", color=TEXT_C, fontsize=8)
    ax.set_ylabel("PSD (dB/Hz)", color=TEXT_C, fontsize=8)
    ax.set_title("Welch PSD  50–500 Hz", color=TEXT_C, fontsize=9)
    ax.tick_params(colors=TEXT_C, labelsize=7)
    ax.grid(color=GRID_C, alpha=0.4, lw=0.5)


def draw_bars(ax, s_conf, k_conf, n_conf):
    ax.clear()
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
    items = [("SAAB",   s_conf, SAAB_C),
             ("KRAKEN", k_conf, KRAK_C),
             ("NOISE",  n_conf, NOISE_C)]
    ys = [0.72, 0.42, 0.12]
    h  = 0.20
    for (lbl, val, col), yi in zip(items, ys):
        ax.barh(yi, 1.0, height=h, color=GRID_C, alpha=0.35)
        ax.barh(yi, val, height=h, color=col, alpha=0.9)
        ax.text(-0.03, yi, lbl, color=col, fontsize=8,
                fontweight="bold", ha="right", va="center")
        ax.text(1.03, yi, f"{val*100:.0f}%", color=TEXT_C,
                fontsize=8, ha="left", va="center")
    ax.set_xlim(-0.28, 1.18)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Classifier Confidence", color=TEXT_C, fontsize=9)


def draw_status(ax, label):
    ax.clear()
    cfg = {
        "saab":         (SAAB_C,  "SAAB DETECTED"),
        "kraken":       (KRAK_C,  "KRAKEN DETECTED"),
        "both":         (BOTH_C,  "BOTH ACTIVE"),
        "noise":        (NOISE_C, "NO TARGET"),
        "contaminated": ("#ef4444","INTERFERENCE"),
    }
    col, txt = cfg.get(label, (NOISE_C, "NO TARGET"))
    ax.set_facecolor(col + "18")
    for sp in ax.spines.values():
        sp.set_color(col)
        sp.set_linewidth(2)
    ax.text(0.5, 0.55, txt, color=col, fontsize=13, fontweight="bold",
            ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_timeline(ax, all_clips, current_ts):
    ax.clear()
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
    cmap = {"saab": SAAB_C, "kraken": KRAK_C, "both": BOTH_C,
            "noise": GRID_C, "contaminated": "#ef4444"}
    total_s = TOTAL_REAL_S
    for cs, lbl in all_clips:
        x0 = (cs - VID_START).total_seconds() / total_s
        w  = CLIP_DUR_S / total_s
        col = cmap.get(lbl, GRID_C)
        ax.barh(0, w, left=x0, height=1, color=col,
                alpha=0.3 if lbl == "noise" else 0.85)
    cur_x = max(0, min(1, (current_ts - VID_START).total_seconds() / total_s))
    ax.axvline(cur_x, color="#ffffff", lw=2)
    ax.text(cur_x, 1.2, current_ts.strftime("%H:%M:%S"),
            color=TEXT_C, fontsize=8, ha="center",
            transform=ax.get_xaxis_transform())
    for h, m in [(15, 10), (15, 20), (15, 30), (15, 40),
                 (15, 50), (16, 0), (16, 10)]:
        t = dt.datetime(2026, 5, 7, h, m)
        if VID_START <= t <= VID_END:
            xp = (t - VID_START).total_seconds() / total_s
            ax.text(xp, -0.3, t.strftime("%H:%M"), color=GRID_C,
                    fontsize=7, ha="center",
                    transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading AIS & labels...")
    saab_df   = load_saab()
    kraken_df = load_kraken()
    labels    = load_labels()
    wav_files = sorted(DATASET_DIR.glob("*.wav"))

    all_clips = []
    for path in wav_files:
        cs  = dt.datetime.strptime(path.stem[2:], "%Y-%m-%d-%H-%M-%S")
        lbl = labels.get(cs, "noise")
        all_clips.append((cs, lbl))

    psd_cache = precompute_psd(wav_files)

    # Fallback PSD
    f_noise   = list(psd_cache.values())[0]["f_psd"]
    Pdb_noise = np.mean([v["Pdb"] for v in psd_cache.values()], axis=0)

    print(f"Total frames: {TOTAL_FRAMES}  ({TOTAL_VID_S:.0f}s video)")

    fig = plt.figure(figsize=(19.2, 10.8), facecolor=BG)
    gs  = gridspec.GridSpec(2, 2,
                            width_ratios=[7, 3],
                            height_ratios=[9, 1],
                            hspace=0.05, wspace=0.06,
                            left=0.02, right=0.98,
                            top=0.97, bottom=0.03)
    ax_radar = fig.add_subplot(gs[0, 0])
    ax_time  = fig.add_subplot(gs[1, :])

    gs_r = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[0, 1], hspace=0.45)
    ax_spec   = fig.add_subplot(gs_r[0])
    ax_psd    = fig.add_subplot(gs_r[1])
    ax_bars   = fig.add_subplot(gs_r[2])
    ax_status = fig.add_subplot(gs_r[3])

    def frame(i):
        real_t = (i / FPS) * SPEED_UP
        ts     = VID_START + dt.timedelta(seconds=real_t)
        sweep_deg = (real_t * (360 / 3.0)) % 360   # 1 sweep per 3 real seconds

        # Fade
        if i < FADE_FRAMES:
            fig.patch.set_alpha(i / FADE_FRAMES)
        elif i > TOTAL_FRAMES - FADE_FRAMES:
            fig.patch.set_alpha((TOTAL_FRAMES - i) / FADE_FRAMES)
        else:
            fig.patch.set_alpha(1.0)

        # SAAB
        saab_bearing = saab_dist = None
        saab_track_b = []
        if vessel_active(saab_df, ts):
            row = interp_row(saab_df, ts)
            if row is not None:
                saab_bearing = bearing_deg(row["lat"], row["lon"])
                saab_dist    = float(row["distance_m"])
                saab_track_b = get_bearing_track(saab_df, ts)

        # Kraken
        krak_bearing = krak_dist = None
        krak_track_b = []
        if vessel_active(kraken_df, ts):
            row = interp_row(kraken_df, ts)
            if row is not None:
                krak_bearing = bearing_deg(row["lat"], row["lon"])
                krak_dist    = float(row["distance_m"])
                krak_track_b = get_bearing_track(kraken_df, ts)

        # Current clip data
        stem = find_clip_stem(wav_files, ts)
        if stem and stem in psd_cache:
            clip_data = psd_cache[stem]
            f_cur, Pdb_cur = clip_data["f_psd"], clip_data["Pdb"]
            cs = dt.datetime.strptime(stem[2:], "%Y-%m-%d-%H-%M-%S")
            label = labels.get(cs, "noise")
        else:
            clip_data = None
            f_cur, Pdb_cur = f_noise, Pdb_noise
            label = "noise"

        s_c, k_c, n_c = confidences(f_cur, Pdb_cur)

        draw_radar(ax_radar, ts.strftime("%H:%M:%S"), sweep_deg,
                   saab_bearing, saab_dist, saab_track_b, label,
                   krak_bearing, krak_dist, krak_track_b, label)
        draw_spectrogram(ax_spec, clip_data)
        draw_psd(ax_psd, f_cur, Pdb_cur)
        draw_bars(ax_bars, s_c, k_c, n_c)
        draw_status(ax_status, label)
        draw_timeline(ax_time, all_clips, ts)

        if i % 150 == 0:
            print(f"  frame {i:4d}/{TOTAL_FRAMES}  {ts.strftime('%H:%M:%S')}  {label}")

    anim = FuncAnimation(fig, frame, frames=TOTAL_FRAMES,
                         interval=1000 / FPS, blit=False)
    out  = OUT_DIR / "radar_demo.mp4"
    writer = FFMpegWriter(fps=FPS, bitrate=5000,
                          extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p"])
    print(f"\nRendering → {out}")
    anim.save(str(out), writer=writer, dpi=100,
              savefig_kwargs={"facecolor": BG})
    print(f"Done → {out}")


if __name__ == "__main__":
    main()
