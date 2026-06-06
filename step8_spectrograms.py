"""
Step 8 — Спектрограми SAAB і Kraken кліпів (окремі файли).
Кожен кліп — колонка. Об'єднані в один panel з duty-cycle gaps між кліпами.
"""

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft as scipy_stft
from pathlib import Path
import csv, datetime as dt

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
SR = 48000
GAP_S = 83.0
EPS   = 1e-12


def load_labels():
    labels = {}
    with open(OUT_DIR / "ais_labels.csv") as f:
        for row in csv.DictReader(f):
            stem = row["clip_filename"].replace(".wav", "")
            cs   = dt.datetime.strptime(stem[2:], "%Y-%m-%d-%H-%M-%S")
            labels[cs] = row["label"]
    return labels


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR
    return audio


def build_joined_stft(paths, nperseg=4096, noverlap=3072, fmax=2000):
    """Concatenate clips with gap silence, compute STFT."""
    gap = np.zeros(int(GAP_S * SR), dtype="float32")
    parts = []
    for i, p in enumerate(paths):
        parts.append(load_audio(p))
        if i < len(paths) - 1:
            parts.append(gap)
    audio = np.concatenate(parts)

    f, t, Zxx = scipy_stft(audio, fs=SR, nperseg=nperseg, noverlap=noverlap, window="hann")
    Sdb  = 10 * np.log10(np.abs(Zxx) ** 2 + EPS)
    mask = (f >= 50) & (f <= fmax)
    return t, f[mask], Sdb[mask], audio


def clip_boundaries(paths):
    """Returns list of (start_s, end_s) for each clip in the concatenated audio."""
    bounds = []
    cursor = 0.0
    for p in paths:
        audio = load_audio(p)
        dur   = len(audio) / SR
        bounds.append((cursor, cursor + dur))
        cursor += dur + GAP_S
    return bounds


def plot_spectrogram(paths, label, out_path, fmax=2000):
    print(f"  Building {label} spectrogram ({len(paths)} clips)...")
    t, f, Sdb, audio_full = build_joined_stft(paths, fmax=fmax)
    bounds = clip_boundaries(paths)
    timestamps = [dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S").strftime("%H:%M:%S")
                  for p in paths]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9),
                             gridspec_kw={"height_ratios": [1, 4], "hspace": 0.08})
    fig.patch.set_facecolor("#0a0a1a")

    color = "#3b82f6" if label == "SAAB" else "#22c55e"

    # --- Waveform ---
    ax0 = axes[0]
    ax0.set_facecolor("#0a0a1a")
    t_wave = np.linspace(0, len(audio_full) / SR, len(audio_full))
    ax0.plot(t_wave, audio_full, lw=0.3, color=color, rasterized=True)
    for (s, e) in bounds:
        ax0.axvspan(s, e, alpha=0.12, color=color)
    ax0.set_xlim(0, t_wave[-1])
    ax0.set_ylabel("Amplitude", color="#e0e0ff", fontsize=9)
    ax0.set_title(f"{label} — Spectrogram  (50 Hz – {fmax} Hz)  ·  {len(paths)} clips",
                  color="#e0e0ff", fontsize=13, fontweight="bold", pad=10)
    ax0.tick_params(colors="#e0e0ff", labelsize=7)
    ax0.set_xticks([])
    for sp in ax0.spines.values():
        sp.set_color("#1a1a3a")

    # --- Spectrogram ---
    ax1 = axes[1]
    ax1.set_facecolor("#0a0a1a")
    vmin = np.percentile(Sdb, 5)
    vmax = np.percentile(Sdb, 99)
    im = ax1.pcolormesh(t, f / 1000, Sdb, shading="auto",
                        cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)

    # BPF markers
    if label == "SAAB":
        for hz, name in [(118.65, "BPF 118.7"), (74.71, "f0 74.7"),
                         (237.3, "2×BPF"), (355.95, "3×BPF")]:
            ax1.axhline(hz / 1000, color="#3b82f6", lw=1.0, ls="--", alpha=0.7)
            ax1.text(t[-1] * 1.001, hz / 1000, name,
                     color="#3b82f6", fontsize=7, va="center")
    else:
        for hz, name in [(187.5, "BPF 187.5"), (375.0, "2×BPF"),
                         (562.5, "3×BPF"), (750.0, "4×BPF")]:
            ax1.axhline(hz / 1000, color="#22c55e", lw=1.0, ls="--", alpha=0.7)
            ax1.text(t[-1] * 1.001, hz / 1000, name,
                     color="#22c55e", fontsize=7, va="center")

    # Clip boundary lines + timestamp labels
    for (s, e), ts_str in zip(bounds, timestamps):
        ax0.axvline(s, color=color, lw=0.8, alpha=0.5)
        ax1.axvline(s, color=color, lw=0.8, alpha=0.5)
        ax1.text(s + 0.5, fmax / 1000 * 0.97, ts_str,
                 color=color, fontsize=7, alpha=0.9, va="top")

    fig.colorbar(im, ax=ax1, label="dB", pad=0.01).ax.tick_params(colors="#e0e0ff")

    ax1.set_xlabel("Time (s, duty-cycle gaps included)", color="#e0e0ff", fontsize=9)
    ax1.set_ylabel("Frequency (kHz)", color="#e0e0ff", fontsize=9)
    ax1.tick_params(colors="#e0e0ff", labelsize=8)
    ax1.set_xlim(0, t[-1])
    ax1.set_ylim(50 / 1000, fmax / 1000)
    for sp in ax1.spines.values():
        sp.set_color("#1a1a3a")

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def main():
    labels = load_labels()
    all_wavs = sorted(DATASET_DIR.glob("*.wav"))

    saab_paths   = [p for p in all_wavs
                    if labels.get(dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S")) == "saab"]
    kraken_paths = [p for p in all_wavs
                    if labels.get(dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S")) == "kraken"]

    print(f"SAAB: {len(saab_paths)} clips")
    print(f"Kraken: {len(kraken_paths)} clips")

    plot_spectrogram(saab_paths,   "SAAB",   OUT_DIR / "spectrogram_saab.png")
    plot_spectrogram(kraken_paths, "Kraken", OUT_DIR / "spectrogram_kraken.png")


if __name__ == "__main__":
    main()
