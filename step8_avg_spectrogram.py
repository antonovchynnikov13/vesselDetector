"""
Step 8b — Averaged spectrogram for SAAB and Kraken.
Each clip → STFT → Sdb. Average Sdb across all clips per class.
Output: plots/spectrogram_avg_saab.png, plots/spectrogram_avg_kraken.png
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
SR          = 48000
EPS         = 1e-12
NPERSEG     = 4096
NOVERLAP    = 3072
FMIN        = 50
FMAX        = 750


def load_labels():
    labels = {}
    with open(OUT_DIR / "ais_labels.csv") as f:
        for row in csv.DictReader(f):
            stem = row["clip_filename"].replace(".wav", "")
            cs   = dt.datetime.strptime(stem[2:], "%Y-%m-%d-%H-%M-%S")
            labels[cs] = row["label"]
    return labels


def clip_stft(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR
    f, t, Zxx = scipy_stft(audio, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann")
    Sdb = 10 * np.log10(np.abs(Zxx) ** 2 + EPS)
    mask = (f >= FMIN) & (f <= FMAX)
    return t, f[mask], Sdb[mask]


def averaged_spectrogram(paths):
    """Compute mean Sdb across clips. All clips same duration → same shape."""
    print(f"  Computing average over {len(paths)} clips...")
    acc = None
    t_ref, f_ref = None, None
    for p in paths:
        t, f, Sdb = clip_stft(p)
        if acc is None:
            acc   = Sdb.astype(np.float64)
            t_ref = t
            f_ref = f
        else:
            # Clips may differ by 1 frame — trim to minimum
            min_t = min(acc.shape[1], Sdb.shape[1])
            acc   = acc[:, :min_t] + Sdb[:, :min_t]
            t_ref = t_ref[:min_t]
    return t_ref, f_ref, acc / len(paths)


def plot_avg(paths, label, out_path):
    t, f, Sdb = averaged_spectrogram(paths)

    color = "#3b82f6" if label == "SAAB" else "#22c55e"

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#0a0a1a")
    ax.set_facecolor("#0a0a1a")

    vmin = np.percentile(Sdb, 5)
    vmax = np.percentile(Sdb, 99)
    im = ax.pcolormesh(t, f / 1000, Sdb, shading="auto",
                       cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)

    # BPF markers
    if label == "SAAB":
        markers = [(118.65, "BPF 118.7"), (74.71, "f0 74.7"),
                   (237.3, "2×BPF"), (355.95, "3×BPF")]
    else:
        markers = [(187.5, "BPF 187.5"), (375.0, "2×BPF"),
                   (562.5, "3×BPF"), (750.0, "4×BPF")]

    for hz, name in markers:
        ax.axhline(hz / 1000, color=color, lw=1.2, ls="--", alpha=0.8)
        ax.text(t[-1] * 1.002, hz / 1000, name,
                color=color, fontsize=8, va="center")

    cb = fig.colorbar(im, ax=ax, label="dB", pad=0.01)
    cb.ax.tick_params(colors="#e0e0ff")

    ax.set_title(f"{label} — Averaged Spectrogram  ({len(paths)} clips)  |  50 Hz – {FMAX} Hz",
                 color="#e0e0ff", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Time within clip (s)", color="#e0e0ff", fontsize=10)
    ax.set_ylabel("Frequency (kHz)", color="#e0e0ff", fontsize=10)
    ax.tick_params(colors="#e0e0ff", labelsize=8)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(FMIN / 1000, FMAX / 1000)
    for sp in ax.spines.values():
        sp.set_color("#1a1a3a")

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def main():
    labels   = load_labels()
    all_wavs = sorted(DATASET_DIR.glob("*.wav"))

    saab_paths   = [p for p in all_wavs
                    if labels.get(dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S")) == "saab"]
    kraken_paths = [p for p in all_wavs
                    if labels.get(dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S")) == "kraken"]

    print(f"SAAB: {len(saab_paths)} clips")
    print(f"Kraken: {len(kraken_paths)} clips")

    plot_avg(saab_paths,   "SAAB",   OUT_DIR / "spectrogram_avg_saab.png")
    plot_avg(kraken_paths, "Kraken", OUT_DIR / "spectrogram_avg_kraken.png")


if __name__ == "__main__":
    main()
