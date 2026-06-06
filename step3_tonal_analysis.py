"""
Step 3 — Tonal / BPF analysis для USV_A
Welch PSD з високим розділенням, пошук гармонік, порівняння з ambient.

USV_A кліпи: 15-18-35 … 15-27-17 (CEST)
Ambient: кліпи де RMS < 0.01
"""

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch, find_peaks
from pathlib import Path
import csv

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

SR          = 48000
NPERSEG     = 65536        # ~1.37 s window → freq resolution = 48000/65536 ≈ 0.73 Hz
NOVERLAP    = NPERSEG // 2
FREQ_MIN    = 50
FREQ_MAX    = 1000
ZOOM_MAX    = 300

# prominence threshold (dB над локальним шумовим підлогою)
PROMINENCE_DB = 3.0
# tolerance для визначення гармонік (±%)
HARMONIC_TOL  = 0.01   # 1%
HARMONIC_MIN_COUNT = 3      # мінімум 3 послідовні гармоніки (1×, 2×, 3×)
HARMONIC_F0_MAX    = 200.0  # f0 нижче 200 Hz
HARMONIC_MIN_SNR   = 15.0   # всі гармоніки мають SNR > 15 dB

USV_A_CLIPS = [
    "8_2026-05-07-15-34-13.wav",
    "8_2026-05-07-15-42-54.wav",
    "8_2026-05-07-15-46-22.wav",
    "8_2026-05-07-15-48-06.wav",
    "8_2026-05-07-15-51-36.wav",
    "8_2026-05-07-15-53-20.wav",
    "8_2026-05-07-15-55-04.wav",
    "8_2026-05-07-15-56-48.wav",
    "8_2026-05-07-15-58-32.wav",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(name):
    audio, sr = sf.read(DATASET_DIR / name, dtype="float32")
    assert sr == SR
    return audio


def rms(audio):
    return float(np.sqrt(np.mean(audio ** 2)))


def welch_psd(audio, nperseg=NPERSEG, noverlap=NOVERLAP):
    """Returns (f, Pdb) trimmed to FREQ_MIN–FREQ_MAX."""
    f, P = welch(audio, fs=SR, nperseg=nperseg, noverlap=noverlap,
                 window="hann", scaling="density")
    Pdb = 10 * np.log10(P + 1e-20)
    mask = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    return f[mask], Pdb[mask]


def mean_psd(clips):
    """Average PSD (linear domain) over list of clip names."""
    P_sum = None
    for name in clips:
        audio = load(name)
        f, Pdb = welch_psd(audio)
        P_lin = 10 ** (Pdb / 10)
        P_sum = P_lin if P_sum is None else P_sum + P_lin
    P_mean_db = 10 * np.log10(P_sum / len(clips))
    return f, P_mean_db


def find_tonal_peaks(f, Pdb, prominence=PROMINENCE_DB, min_freq=FREQ_MIN):
    freq_res = f[1] - f[0]
    # мінімальна відстань між піками: 1 Hz
    min_dist = max(1, int(1.0 / freq_res))
    peaks_idx, props = find_peaks(Pdb, prominence=prominence, distance=min_dist)
    peaks_f   = f[peaks_idx]
    peaks_amp = Pdb[peaks_idx]
    peaks_pro = props["prominences"]
    # фільтруємо нижню межу
    mask = peaks_f >= min_freq
    return peaks_f[mask], peaks_amp[mask], peaks_pro[mask]


def detect_harmonics(freqs, snr_map, tol=HARMONIC_TOL,
                     min_count=HARMONIC_MIN_COUNT,
                     f0_max=HARMONIC_F0_MAX,
                     min_snr=HARMONIC_MIN_SNR):
    """
    Строгий детектор гармонічних серій:
      - f0 < f0_max Hz
      - мінімум min_count послідовніх гармонік (1×f0, 2×f0, 3×f0, ...)
        тобто кожен порядок n=1,2,...,N присутній
      - tolerance ±tol на кожну гармоніку
      - всі гармоніки мають SNR > min_snr dB

    Повертає список dict із деталями кожної серії.
    """
    freqs = np.sort(freqs)
    results = []

    for f0 in freqs:
        if f0 >= f0_max:
            continue

        # шукаємо послідовні кратні: n=1(f0 сам), n=2, n=3, ...
        series_orders = [1]   # перший елемент — сам f0 (n=1)
        series_freqs  = [f0]

        n = 2
        while True:
            target = f0 * n
            if target > freqs[-1] * 1.01:
                break
            # шукаємо найближчий пік до target
            diffs = np.abs(freqs - target)
            best_idx = np.argmin(diffs)
            best_f   = freqs[best_idx]
            if abs(best_f - target) / target <= tol:
                series_orders.append(n)
                series_freqs.append(best_f)
                n += 1
            else:
                break   # серія перервалась — вимагаємо послідовність

        if len(series_freqs) < min_count:
            continue

        # перевірка SNR для кожної гармоніки
        snrs = [snr_map.get(round(fh, 2), 0.0) for fh in series_freqs]
        if any(s < min_snr for s in snrs):
            continue

        results.append({
            "f0": f0,
            "orders": series_orders,
            "freqs": series_freqs,
            "snrs": snrs,
            "n_harmonics": len(series_freqs),
            "snr_min": min(snrs),
            "snr_max": max(snrs),
        })

    # Видаляємо дублі: якщо f0_a ≈ n × f0_b — залишаємо меншу (справжню фундаментальну)
    filtered = []
    for r in results:
        is_subharmonic = False
        for other in results:
            if other is r:
                continue
            ratio = r["f0"] / other["f0"]
            n = round(ratio)
            if n >= 2 and abs(ratio - n) / n <= tol:
                is_subharmonic = True
                break
        if not is_subharmonic:
            filtered.append(r)

    return filtered


def noise_floor(Pdb, percentile=20):
    """Median-like estimate of noise floor."""
    return np.percentile(Pdb, percentile)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --- USV_A mean PSD ---
    print("Computing USV_A mean PSD...")
    f_usv, Pdb_usv = mean_psd(USV_A_CLIPS)

    # --- Ambient кліпи (RMS < 0.01) ---
    print("Finding ambient clips...")
    all_wavs = sorted(DATASET_DIR.glob("*.wav"))
    ambient_clips = []
    for wav in all_wavs:
        if rms(load(wav.name)) < 0.01:
            ambient_clips.append(wav.name)
    print(f"  Ambient clips: {len(ambient_clips)}")

    # Беремо до 30 ambient для усереднення
    ambient_sample = ambient_clips[:30]
    f_amb, Pdb_amb = mean_psd(ambient_sample)

    # --- Знаходимо піки ---
    print("Finding peaks...")
    peaks_f, peaks_amp, peaks_pro = find_tonal_peaks(f_usv, Pdb_usv, prominence=PROMINENCE_DB)

    # Перевіряємо чи є пік і в ambient (SNR = amp_usv - amp_amb на тій самій частоті)
    def amp_at(f_arr, Pdb_arr, target_f):
        idx = np.argmin(np.abs(f_arr - target_f))
        return Pdb_arr[idx]

    # --- Таблиця піків з SNR ---
    rows = []
    snr_map = {}
    for pf, pa, pp in zip(peaks_f, peaks_amp, peaks_pro):
        amb_amp = amp_at(f_amb, Pdb_amb, pf)
        snr = pa - amb_amp
        snr_map[round(pf, 2)] = round(snr, 2)
        rows.append({
            "freq_hz": round(pf, 2),
            "amp_db": round(pa, 2),
            "prominence_db": round(pp, 2),
            "snr_vs_ambient_db": round(snr, 2),
            "is_harmonic": "-",   # заповнимо нижче
        })

    # --- Harmonic detection (строгий) ---
    harmonic_series = detect_harmonics(peaks_f, snr_map)

    # Позначаємо піки що входять у серії
    harmonic_set = set()
    for s in harmonic_series:
        for fh in s["freqs"]:
            harmonic_set.add(round(fh, 2))
    for row in rows:
        if row["freq_hz"] in harmonic_set:
            row["is_harmonic"] = "YES"

    # --- Виводимо таблицю піків ---
    print(f"\n{'Freq (Hz)':>10} {'Amp (dB)':>10} {'Prom (dB)':>10} {'SNR vs amb':>12} {'Harmonic?':>12}")
    print("-" * 58)
    for row in rows:
        print(f"{row['freq_hz']:>10.2f} {row['amp_db']:>10.2f} "
              f"{row['prominence_db']:>10.2f} {row['snr_vs_ambient_db']:>12.2f} "
              f"{row['is_harmonic']:>12}")

    # --- Фінальна таблиця гармонічних серій ---
    print("\n" + "=" * 70)
    print("HARMONIC SERIES SUMMARY")
    print(f"  Rules: f0 < {HARMONIC_F0_MAX} Hz | min {HARMONIC_MIN_COUNT} consecutive harmonics "
          f"| tol {HARMONIC_TOL*100:.0f}% | SNR > {HARMONIC_MIN_SNR} dB")
    print("=" * 70)
    if harmonic_series:
        print(f"\n{'#':>3} {'f0 (Hz)':>10} {'N harm':>8} {'SNR min':>10} {'SNR max':>10}  Harmonics")
        print("-" * 70)
        for i, s in enumerate(harmonic_series, 1):
            harm_str = "  ".join(f"{fh:.1f}Hz(×{n})" for n, fh in zip(s["orders"], s["freqs"]))
            print(f"{i:>3} {s['f0']:>10.2f} {s['n_harmonics']:>8} "
                  f"{s['snr_min']:>10.1f} {s['snr_max']:>10.1f}  {harm_str}")

        # Перевірка субгармонік між серіями
        if len(harmonic_series) >= 2:
            print("\n--- Cross-series subharmonic check ---")
            for i, s1 in enumerate(harmonic_series):
                for j, s2 in enumerate(harmonic_series):
                    if i >= j:
                        continue
                    ratio = s2["f0"] / s1["f0"]
                    n = round(ratio)
                    if abs(ratio - n) / n <= 0.03:
                        print(f"  f0={s1['f0']:.2f} Hz  and  f0={s2['f0']:.2f} Hz: "
                              f"ratio={ratio:.3f} ≈ {n}×  → SUBHARMONIC (same source)")
                    else:
                        print(f"  f0={s1['f0']:.2f} Hz  and  f0={s2['f0']:.2f} Hz: "
                              f"ratio={ratio:.3f}  → INDEPENDENT sources")
    else:
        print("\n  No harmonic series found above threshold.")

    # --- CSV ---
    csv_path = OUT_DIR / "kraken_peaks.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved → {csv_path}")

    # --- Plots ---
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    fig.suptitle("Kraken Tonal Analysis — Welch PSD  (nperseg=65536, res≈0.73 Hz)",
                 fontsize=12, fontweight="bold")

    for ax_i, (ax, xlim, title) in enumerate(zip(
        axes,
        [(FREQ_MIN, FREQ_MAX), (FREQ_MIN, ZOOM_MAX)],
        [f"Full range {FREQ_MIN}–{FREQ_MAX} Hz", f"Zoom {FREQ_MIN}–{ZOOM_MAX} Hz"]
    )):
        mask_usv = (f_usv >= xlim[0]) & (f_usv <= xlim[1])
        mask_amb = (f_amb >= xlim[0]) & (f_amb <= xlim[1])

        ax.plot(f_usv[mask_usv], Pdb_usv[mask_usv],
                color="#2563eb", lw=0.8, label="Kraken (mean 9 clips)", zorder=3)
        ax.plot(f_amb[mask_amb], Pdb_amb[mask_amb],
                color="#9ca3af", lw=0.8, alpha=0.8, label=f"Ambient (mean {len(ambient_sample)} clips)", zorder=2)
        ax.fill_between(f_usv[mask_usv], Pdb_usv[mask_usv], Pdb_amb[mask_amb],
                        where=Pdb_usv[mask_usv] > Pdb_amb[mask_amb],
                        alpha=0.15, color="#2563eb", label="USV above ambient")

        # Annotate peaks в цьому діапазоні
        for pf, pa, pp in zip(peaks_f, peaks_amp, peaks_pro):
            if xlim[0] <= pf <= xlim[1]:
                is_harm = round(pf, 2) in harmonic_set
                color = "#dc2626" if is_harm else "#f97316"
                ax.axvline(pf, color=color, lw=0.8, alpha=0.6, linestyle="--")
                ax.annotate(f"{pf:.1f}",
                            xy=(pf, pa), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=7,
                            color=color, fontweight="bold" if is_harm else "normal")

        ax.set_xlim(xlim)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (dB/Hz)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="both", alpha=0.25)

        # f0 markers для кожної серії — різні кольори
        colors_series = ["#dc2626", "#16a34a", "#9333ea", "#ea580c"]
        for si, s in enumerate(harmonic_series):
            c = colors_series[si % len(colors_series)]
            if xlim[0] <= s["f0"] <= xlim[1]:
                ax.axvline(s["f0"], color=c, lw=2.0, alpha=0.5,
                           label=f"f0={s['f0']:.1f}Hz (×{s['n_harmonics']})")

    plt.tight_layout()
    out = OUT_DIR / "kraken_tonal_peaks.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out}")


if __name__ == "__main__":
    main()
