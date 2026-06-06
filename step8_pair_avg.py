"""
Averaged spectrogram for 2 specific clips each:
  SAAB:   15:18:35 + 15:25:33
  Kraken: 15:48:06 + 15:58:32
"""

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft as scipy_stft
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
SR          = 48000
EPS         = 1e-12
NPERSEG     = 8192
NOVERLAP    = 7168
FMIN        = 50
FMAX        = 750

CLIPS = {
    "saab": [
        "8_2026-05-07-15-18-35.wav",
        "8_2026-05-07-15-25-33.wav",
    ],
    "kraken": [
        "8_2026-05-07-15-48-06.wav",
        "8_2026-05-07-15-58-32.wav",
    ],
}

BPF = {
    "saab":   [(74.71, "f0 74.7 Hz"), (118.65, "BPF 118.7 Hz"),
               (237.3, "2×BPF 237.3 Hz"), (355.95, "3×BPF 356.0 Hz")],
    "kraken": [(187.5, "BPF 187.5 Hz"), (375.0, "2×BPF 375.0 Hz"),
               (562.5, "3×BPF 562.5 Hz")],
}

COLORS = {"saab": "#3b82f6", "kraken": "#22c55e"}
TITLES = {"saab": "SAAB  (avg 15:18:35 + 15:25:33 CEST)",
          "kraken": "Kraken  (avg 15:48:06 + 15:58:32 CEST)"}


def clip_stft(path):
    audio, _ = sf.read(path, dtype="float32")
    f, t, Zxx = scipy_stft(audio, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann")
    Sdb = 10 * np.log10(np.abs(Zxx) ** 2 + EPS)
    mask = (f >= FMIN) & (f <= FMAX)
    return t, f[mask], Sdb[mask]


def avg_two(paths):
    t0, f0, S0 = clip_stft(paths[0])
    t1, f1, S1 = clip_stft(paths[1])
    n = min(S0.shape[1], S1.shape[1])
    return t0[:n], f0, (S0[:, :n] + S1[:, :n]) / 2


def plot_avg(label, out_path):
    color   = COLORS[label]
    paths   = [DATASET_DIR / c for c in CLIPS[label]]
    markers = BPF[label]

    t, f, Sdb = avg_two(paths)

    vmin = np.percentile(Sdb, 2)
    vmax = np.percentile(Sdb, 99.5)

    fig, ax = plt.subplots(figsize=(13, 6), facecolor="#0a0a1a")
    ax.set_facecolor("#0a0a1a")

    ax.pcolormesh(t, f / 1000, Sdb, shading="auto",
                  cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)

    for hz, name in markers:
        if hz <= FMAX:
            ax.axhline(hz / 1000, color=color, lw=1.3, ls="--", alpha=0.85)
            ax.text(t[-1] * 0.995, hz / 1000 + 0.007, name,
                    color=color, fontsize=9, ha="right", va="bottom")

    ax.set_title(TITLES[label], color="#e0e0ff", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Time within clip (s)", color="#9090b0", fontsize=10)
    ax.set_ylabel("Frequency (kHz)",      color="#9090b0", fontsize=10)
    ax.tick_params(colors="#e0e0ff", labelsize=8)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(FMIN / 1000, FMAX / 1000)
    for sp in ax.spines.values():
        sp.set_color("#1a1a3a")

    cb = fig.colorbar(plt.cm.ScalarMappable(
            cmap="inferno", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
        ax=ax, pad=0.01, label="dB")
    cb.ax.tick_params(colors="#e0e0ff", labelsize=8)
    cb.set_label("dB", color="#e0e0ff")

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    plt.close(fig)
    print(f"Saved → {out_path}")


def main():
    plot_avg("saab",   OUT_DIR / "spectrogram_saab_pair.png")
    plot_avg("kraken", OUT_DIR / "spectrogram_kraken_pair.png")


if __name__ == "__main__":
    main()
