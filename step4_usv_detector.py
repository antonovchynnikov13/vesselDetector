"""
Step 4 — USV_A Harmonic Presence Detector
Acoustic passport: two harmonic series confirmed in step3.

Series 1: f0 = 74.71 Hz  (×1, ×2, ×3)
Series 2: f0 = 118.65 Hz (×1, ×2, ×3, ×4)

For each of 210 clips:
  - Welch PSD (nperseg=65536)
  - Per expected harmonic: check for peak within ±1% window → add SNR to score
  - score_s1, score_s2, score_combined
  - detected = combined > threshold (mean + 2×std from quiet clips RMS < 0.005)

Output: CSV + timeline plot
"""

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from pathlib import Path
import csv
import datetime

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

SR       = 48000
NPERSEG  = 65536
NOVERLAP = NPERSEG // 2
FREQ_MIN = 50
FREQ_MAX = 1000
TOL      = 0.01   # ±1% вікно

# Акустичний паспорт USV_A
SERIES_1 = {"name": "S1", "f0": 74.71,  "orders": [1, 2, 3]}
SERIES_2 = {"name": "S2", "f0": 118.65, "orders": [1, 2, 3, 4]}

# Відоме вікно USV_A (CEST)
USV_A_START = datetime.time(15, 18, 0)
USV_A_END   = datetime.time(15, 29, 0)

QUIET_RMS_THRESHOLD = 0.005


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR
    return audio


def rms(audio):
    return float(np.sqrt(np.mean(audio ** 2)))


def welch_psd_db(audio):
    f, P = welch(audio, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP,
                 window="hann", scaling="density")
    Pdb = 10 * np.log10(P + 1e-20)
    mask = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    return f[mask], Pdb[mask]


def local_noise_floor(f, Pdb, target_f, window_hz=20.0):
    """Noise floor: median PSD в ±window_hz навколо target, виключаючи ±tol пік."""
    tol_hz = target_f * TOL
    mask = (
        (np.abs(f - target_f) > tol_hz) &
        (f >= target_f - window_hz) &
        (f <= target_f + window_hz)
    )
    if mask.sum() < 3:
        # fallback — ширше вікно
        mask = (f >= target_f - 50) & (f <= target_f + 50) & (np.abs(f - target_f) > tol_hz)
    return float(np.median(Pdb[mask])) if mask.sum() > 0 else float(np.median(Pdb))


def harmonic_snr(f, Pdb, expected_f):
    """
    Шукає пік у вікні ±1% від expected_f.
    Повертає SNR над локальним noise floor (dB), або 0 якщо пік не знайдено.
    """
    tol_hz = expected_f * TOL
    mask = (f >= expected_f - tol_hz) & (f <= expected_f + tol_hz)
    if not mask.any():
        return 0.0, False
    peak_db = float(Pdb[mask].max())
    nf      = local_noise_floor(f, Pdb, expected_f)
    snr     = peak_db - nf
    found   = snr > 0
    return max(snr, 0.0), found


def score_series(f, Pdb, series):
    """Сума SNR по всіх очікуваних гармоніках серії."""
    total_snr = 0.0
    n_found   = 0
    details   = []
    for n in series["orders"]:
        expected_f = series["f0"] * n
        snr, found = harmonic_snr(f, Pdb, expected_f)
        total_snr += snr
        n_found   += int(found)
        details.append({"order": n, "expected_hz": round(expected_f, 2),
                        "snr": round(snr, 2), "found": found})
    return round(total_snr, 2), n_found, details


def parse_timestamp(stem):
    """'8_2026-05-07-15-18-35' → datetime"""
    ts_str = stem[2:]   # '2026-05-07-15-18-35'
    return datetime.datetime.strptime(ts_str, "%Y-%m-%d-%H-%M-%S")


def in_usv_window(dt):
    t = dt.time()
    return USV_A_START <= t <= USV_A_END


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    wav_files = sorted(DATASET_DIR.glob("*.wav"))
    print(f"Processing {len(wav_files)} clips...")

    records = []

    for i, path in enumerate(wav_files, 1):
        audio = load(path)
        r     = rms(audio)
        f, Pdb = welch_psd_db(audio)
        dt    = parse_timestamp(path.stem)

        s1, n1, _ = score_series(f, Pdb, SERIES_1)
        s2, n2, _ = score_series(f, Pdb, SERIES_2)
        combined  = round(s1 + s2, 2)

        records.append({
            "filename":        path.name,
            "timestamp":       dt.strftime("%Y-%m-%d %H:%M:%S"),
            "rms":             round(r, 6),
            "score_s1":        s1,
            "score_s2":        s2,
            "score_combined":  combined,
            "in_usv_window":   in_usv_window(dt),
            "detected":        None,   # заповнимо після threshold
        })

        if i % 20 == 0 or i == len(wav_files):
            print(f"  [{i:03d}/{len(wav_files)}] {path.name}  s1={s1:.1f}  s2={s2:.1f}  combined={combined:.1f}")

    # --- Threshold: mean + 2×std від quiet кліпів ---
    quiet_scores = [r["score_combined"] for r in records if r["rms"] < QUIET_RMS_THRESHOLD]
    threshold = float(np.mean(quiet_scores) + 2 * np.std(quiet_scores))
    print(f"\nQuiet clips: {len(quiet_scores)}")
    print(f"Threshold (mean+2σ): {threshold:.2f} dB")

    for r in records:
        r["detected"] = r["score_combined"] > threshold

    # --- Detection summary ---
    detected = [r for r in records if r["detected"]]
    in_window_detected = [r for r in detected if r["in_usv_window"]]
    in_window_all = [r for r in records if r["in_usv_window"]]
    outside_detected = [r for r in detected if not r["in_usv_window"]]

    print(f"\n=== Detection Results ===")
    print(f"  Detected clips total:          {len(detected)}")
    print(f"  USV_A window clips (15:18–15:29): {len(in_window_all)}")
    print(f"  Correctly detected (in window):   {len(in_window_detected)} / {len(in_window_all)}")
    print(f"  False positives (outside window): {len(outside_detected)}")
    print(f"\n  Recall:    {len(in_window_detected)/max(len(in_window_all),1)*100:.1f}%")
    print(f"  Precision: {len(in_window_detected)/max(len(detected),1)*100:.1f}%")

    if outside_detected:
        print("\n  False positive clips:")
        for r in outside_detected:
            print(f"    {r['filename']}  combined={r['score_combined']:.1f}  rms={r['rms']:.4f}")

    # --- CSV ---
    csv_path = OUT_DIR / "usv_a_detection.csv"
    fieldnames = ["filename", "timestamp", "rms", "score_s1", "score_s2",
                  "score_combined", "in_usv_window", "detected"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"\nCSV saved → {csv_path}")

    # --- Timeline plot ---
    indices   = list(range(len(records)))
    combined  = [r["score_combined"] for r in records]
    s1_scores = [r["score_s1"] for r in records]
    s2_scores = [r["score_s2"] for r in records]
    labels    = [r["timestamp"][11:16] for r in records]   # HH:MM

    fig, axes = plt.subplots(2, 1, figsize=(20, 10), gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle("USV_A Harmonic Presence Score — all 210 clips", fontsize=12, fontweight="bold")

    # Top: combined score
    ax = axes[0]
    ax.fill_between(indices, combined, alpha=0.25, color="#2563eb")
    ax.plot(indices, combined, lw=1.0, color="#2563eb", label="Combined score (S1+S2)")

    # USV_A window shading
    usv_idx = [i for i, r in enumerate(records) if r["in_usv_window"]]
    if usv_idx:
        ax.axvspan(min(usv_idx) - 0.5, max(usv_idx) + 0.5,
                   alpha=0.15, color="#16a34a", label="USV_A known window (15:18–15:29)")

    # Threshold line
    ax.axhline(threshold, color="#dc2626", lw=1.5, linestyle="--",
               label=f"Threshold = {threshold:.1f} dB (mean+2σ quiet)")

    # Mark detected
    det_idx   = [i for i, r in enumerate(records) if r["detected"]]
    det_score = [combined[i] for i in det_idx]
    ax.scatter(det_idx, det_score, color="#dc2626", s=30, zorder=5, label="Detected")

    ax.set_ylabel("Score (sum SNR, dB)")
    ax.set_xlim(-1, len(records))
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    step = 10
    ax.set_xticks(range(0, len(labels), step))
    ax.set_xticklabels([labels[i] for i in range(0, len(labels), step)],
                       rotation=45, ha="right", fontsize=7)

    # Bottom: S1 vs S2 separately
    ax2 = axes[1]
    ax2.plot(indices, s1_scores, lw=0.8, color="#f97316", label=f"S1 (f0=74.71 Hz)")
    ax2.plot(indices, s2_scores, lw=0.8, color="#9333ea", label=f"S2 (f0=118.65 Hz)")
    if usv_idx:
        ax2.axvspan(min(usv_idx) - 0.5, max(usv_idx) + 0.5, alpha=0.12, color="#16a34a")
    ax2.set_ylabel("Score per series (dB)")
    ax2.set_xlabel("Clip index (chronological)")
    ax2.set_xlim(-1, len(records))
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_xticks(range(0, len(labels), step))
    ax2.set_xticklabels([labels[i] for i in range(0, len(labels), step)],
                        rotation=45, ha="right", fontsize=7)

    plt.tight_layout()
    out = OUT_DIR / "usv_a_detection_timeline.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out}")


if __name__ == "__main__":
    main()
