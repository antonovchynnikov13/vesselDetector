"""
Step 6 — AIS-based labeling для 210 WAV кліпів.

SAAB timestamps.xlsx:
  - time = datetime.time, raw offset -12h від CEST (тобто +12h щоб отримати CEST)
  - speed_mps: рухається якщо > 0.3 більше 15с підряд

Kraken timestamps.xlsx:
  - Time = datetime з неправильним offset
  - реальний UTC = Time - timedelta(hours=2, minutes=8, seconds=10)
  - CEST = UTC + 2h

Виключені вікна (contaminated):
  - SAAB 15:19–15:23 (патрульний катер)
  - SAAB 15:59–16:03 (вантажне судно)

Label: saab / kraken / both / noise / contaminated
"""

import pandas as pd
import numpy as np
import datetime as dt
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

CLIP_DUR    = dt.timedelta(seconds=21)
CLIP_DATE   = dt.date(2026, 5, 7)
SPEED_GATE       = 0.3   # m/s
SAAB_MIN_ROWS    = 15    # SAAB: ~1 рядок/с → 15 рядків = 15с руху
KRAKEN_MIN_ROWS  = 1     # Kraken: ~1 рядок/9с → достатньо 1 рядка з speed>0.3

# Contaminated windows (CEST) — виключаємо незалежно від SAAB/Kraken активності
CONTAMINATED = [
    (dt.time(15, 19, 0), dt.time(15, 23, 0)),
    (dt.time(15, 59, 0), dt.time(16,  3, 0)),
]


# ---------------------------------------------------------------------------
# Load & parse AIS
# ---------------------------------------------------------------------------

def load_saab():
    df = pd.read_excel("SAAB timestamps.xlsx")
    # time = datetime.time, raw − 12h від CEST → додаємо 12h
    def to_cest(t):
        base = dt.datetime.combine(CLIP_DATE, t)
        return base + dt.timedelta(hours=12)
    df["cest"] = df["time"].apply(to_cest)
    df = df.sort_values("cest").reset_index(drop=True)
    return df


def load_kraken():
    df = pd.read_excel("Kraken timestamps.xlsx")
    # Time - timedelta(2h8m10s) = UTC, потім +2h = CEST
    correction = dt.timedelta(hours=2, minutes=8, seconds=10)
    df["cest"] = df["Time"] - correction + dt.timedelta(hours=2)
    # Нормалізуємо дату до CLIP_DATE (Kraken має 2026-05-08 у назві — артефакт)
    df["cest"] = df["cest"].apply(lambda x: x.replace(year=2026, month=5, day=7))
    df = df.sort_values("cest").reset_index(drop=True)
    return df


def is_moving(df, clip_start, clip_end, min_rows, speed_col="speed_mps"):
    """
    Перевіряє чи був об'єкт в русі протягом кліпу.
    min_rows: мінімальна кількість рядків з speed > SPEED_GATE.
    SAAB (~1 рядок/с): min_rows=15; Kraken (~1/9с): min_rows=1.
    Повертає (moving: bool, mean_dist: float|None)
    """
    mask = (df["cest"] >= clip_start) & (df["cest"] < clip_end)
    sub  = df[mask].copy()
    if sub.empty:
        return False, None

    mean_dist = sub["distance_m"].mean() if "distance_m" in sub.columns else None
    n_moving  = int((sub[speed_col].fillna(0) > SPEED_GATE).sum())

    return n_moving >= min_rows, round(float(mean_dist), 1) if mean_dist is not None else None


def is_contaminated(clip_start_time):
    for (cs, ce) in CONTAMINATED:
        ws = dt.datetime.combine(CLIP_DATE, cs)
        we = dt.datetime.combine(CLIP_DATE, ce)
        if clip_start_time < we and (clip_start_time + CLIP_DUR) > ws:
            return True
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading AIS data...")
    saab   = load_saab()
    kraken = load_kraken()

    print(f"  SAAB:   {len(saab)} rows, CEST {saab['cest'].iloc[0].strftime('%H:%M:%S')} → {saab['cest'].iloc[-1].strftime('%H:%M:%S')}")
    print(f"  Kraken: {len(kraken)} rows, CEST {kraken['cest'].iloc[0].strftime('%H:%M:%S')} → {kraken['cest'].iloc[-1].strftime('%H:%M:%S')}")

    wav_files = sorted(DATASET_DIR.glob("*.wav"))
    print(f"\nProcessing {len(wav_files)} clips...")

    records = []
    label_counts = {"saab": 0, "kraken": 0, "both": 0, "noise": 0, "contaminated": 0}

    for path in wav_files:
        stem   = path.stem  # '8_2026-05-07-15-18-35'
        ts_str = stem[2:]
        clip_start = dt.datetime.strptime(ts_str, "%Y-%m-%d-%H-%M-%S")
        clip_end   = clip_start + CLIP_DUR

        contaminated = is_contaminated(clip_start)

        saab_moving, saab_dist   = is_moving(saab,   clip_start, clip_end, min_rows=SAAB_MIN_ROWS)
        krak_moving, krak_dist   = is_moving(kraken, clip_start, clip_end, min_rows=KRAKEN_MIN_ROWS)

        if contaminated:
            label = "contaminated"
        elif saab_moving and krak_moving:
            label = "both"
        elif saab_moving:
            label = "saab"
        elif krak_moving:
            label = "kraken"
        else:
            label = "noise"

        label_counts[label] += 1

        records.append({
            "clip_filename":   path.name,
            "clip_start_cest": clip_start.strftime("%H:%M:%S"),
            "saab_active":     saab_moving,
            "saab_dist_m":     saab_dist,
            "kraken_active":   krak_moving,
            "kraken_dist_m":   krak_dist,
            "label":           label,
        })

    # --- Summary ---
    print("\n=== Label Distribution ===")
    for lbl, cnt in label_counts.items():
        print(f"  {lbl:>15}: {cnt:>4} clips")

    print("\n=== SAAB clips ===")
    for r in records:
        if r["label"] in ("saab", "both"):
            print(f"  {r['clip_start_cest']}  dist={r['saab_dist_m']}m  label={r['label']}")

    print("\n=== Kraken clips ===")
    for r in records:
        if r["label"] in ("kraken", "both"):
            print(f"  {r['clip_start_cest']}  dist={r['kraken_dist_m']}m  label={r['label']}")

    # --- CSV ---
    csv_path = OUT_DIR / "ais_labels.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"\nCSV saved → {csv_path}")

    # --- Timeline plot ---
    fig, ax = plt.subplots(figsize=(20, 4))

    color_map = {
        "saab":         "#2563eb",
        "kraken":       "#16a34a",
        "both":         "#9333ea",
        "noise":        "#e5e7eb",
        "contaminated": "#dc2626",
    }

    for i, r in enumerate(records):
        ax.bar(i, 1, color=color_map[r["label"]], edgecolor="none", width=1.0)

    # Legend
    from matplotlib.patches import Patch
    legend_els = [Patch(facecolor=c, label=l) for l, c in color_map.items()]
    ax.legend(handles=legend_els, loc="upper right", fontsize=8)

    # X labels every 10 clips
    step = 10
    ax.set_xticks(range(0, len(records), step))
    ax.set_xticklabels([records[i]["clip_start_cest"] for i in range(0, len(records), step)],
                       rotation=45, ha="right", fontsize=7)
    ax.set_xlim(-0.5, len(records) - 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Clip (chronological)")
    ax.set_title("AIS-based labels — all 210 clips  (SAAB=blue, Kraken=green, both=purple, noise=grey, contaminated=red)")

    out = OUT_DIR / "ais_labels_timeline.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out}")

    # --- Distance timeline ---
    fig2, axes = plt.subplots(2, 1, figsize=(20, 7), sharex=True)
    fig2.suptitle("AIS Distance from hydrophone — SAAB & Kraken", fontsize=11)

    indices = list(range(len(records)))
    saab_dists = [r["saab_dist_m"] if r["saab_dist_m"] is not None else np.nan for r in records]
    krak_dists = [r["kraken_dist_m"] if r["kraken_dist_m"] is not None else np.nan for r in records]

    axes[0].plot(indices, saab_dists, color="#2563eb", lw=1.2, marker="o", ms=3)
    axes[0].set_ylabel("Distance (m)")
    axes[0].set_title("SAAB")
    axes[0].grid(alpha=0.3)

    axes[1].plot(indices, krak_dists, color="#16a34a", lw=1.2, marker="o", ms=3)
    axes[1].set_ylabel("Distance (m)")
    axes[1].set_title("Kraken")
    axes[1].grid(alpha=0.3)
    axes[1].set_xticks(range(0, len(records), step))
    axes[1].set_xticklabels([records[i]["clip_start_cest"] for i in range(0, len(records), step)],
                             rotation=45, ha="right", fontsize=7)

    out2 = OUT_DIR / "ais_distance_timeline.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    plt.close(fig2)
    print(f"Plot saved → {out2}")


if __name__ == "__main__":
    main()
