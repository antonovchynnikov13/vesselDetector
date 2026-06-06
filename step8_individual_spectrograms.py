"""
Step 8c — Individual clip spectrograms for SAAB-only and Kraken-only clips.
Each clip gets its own panel in a grid. Saves two PNG files.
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
NPERSEG     = 8192        # higher freq resolution (~5.86 Hz/bin)
NOVERLAP    = 7168        # 87.5% overlap → smooth time axis
FMIN        = 50
FMAX        = 750

BPF = {
    "saab":   [(74.71,  "f0"),   (118.65, "BPF"),  (237.3,  "2×"), (355.95, "3×")],
    "kraken": [(187.5,  "BPF"),  (375.0,  "2×"),   (562.5,  "3×"), (750.0,  "4×")],
}
COLORS = {"saab": "#3b82f6", "kraken": "#22c55e"}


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


def plot_grid(paths, label, out_path):
    color = COLORS[label]
    markers = BPF[label]
    n = len(paths)

    # Layout: 2 columns
    ncols = 2
    nrows = (n + 1) // 2
    fig_w = ncols * 8
    fig_h = nrows * 3.5

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h),
                             facecolor="#0a0a1a", squeeze=False)
    fig.suptitle(f"{label.upper()} — Individual Clip Spectrograms  ({FMIN}–{FMAX} Hz)",
                 color="#e0e0ff", fontsize=14, fontweight="bold", y=1.01)

    # Compute global vmin/vmax across all clips for consistent colorscale
    all_sdb = []
    clip_data = []
    for p in paths:
        t, f, Sdb = clip_stft(p)
        clip_data.append((t, f, Sdb, p.stem))
        all_sdb.append(Sdb)

    combined = np.concatenate([s.ravel() for s in all_sdb])
    vmin = np.percentile(combined, 5)
    vmax = np.percentile(combined, 99)

    for idx, (t, f, Sdb, stem) in enumerate(clip_data):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        ax.set_facecolor("#0a0a1a")

        ax.pcolormesh(t, f / 1000, Sdb, shading="auto",
                      cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)

        for hz, name in markers:
            if hz / 1000 <= FMAX / 1000:
                ax.axhline(hz / 1000, color=color, lw=1.0, ls="--", alpha=0.75)
                ax.text(t[-1] * 0.99, hz / 1000 + 0.005, name,
                        color=color, fontsize=7, ha="right", va="bottom")

        # Title = CEST timestamp
        cest_str = stem[2:].replace("-", " ", 2).replace("-", ":", 2).replace(" ", " ")
        # stem format: 8_2026-05-07-15-18-35 → "15:18:35"
        parts = stem[2:].split("-")
        time_str = f"{parts[3]}:{parts[4]}:{parts[5]} CEST"
        ax.set_title(time_str, color="#e0e0ff", fontsize=9, pad=4)

        ax.set_xlim(0, t[-1])
        ax.set_ylim(FMIN / 1000, FMAX / 1000)
        ax.tick_params(colors="#e0e0ff", labelsize=7)
        ax.set_xlabel("s", color="#9090b0", fontsize=7)
        ax.set_ylabel("kHz", color="#9090b0", fontsize=7)
        for sp in ax.spines.values():
            sp.set_color("#1a1a3a")

    # Hide unused subplots
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap="inferno",
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, orientation="vertical",
                      fraction=0.015, pad=0.02, label="dB")
    cb.ax.tick_params(colors="#e0e0ff", labelsize=7)
    cb.set_label("dB", color="#e0e0ff", fontsize=9)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    plt.close(fig)
    print(f"Saved → {out_path}")


def main():
    labels   = load_labels()
    all_wavs = sorted(DATASET_DIR.glob("*.wav"))

    saab_paths   = [p for p in all_wavs
                    if labels.get(dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S")) == "saab"]
    kraken_paths = [p for p in all_wavs
                    if labels.get(dt.datetime.strptime(p.stem[2:], "%Y-%m-%d-%H-%M-%S")) == "kraken"]

    print(f"SAAB-only: {len(saab_paths)} clips")
    plot_grid(saab_paths,   "saab",   OUT_DIR / "spectrogram_clips_saab.png")

    print(f"Kraken-only: {len(kraken_paths)} clips")
    plot_grid(kraken_paths, "kraken", OUT_DIR / "spectrogram_clips_kraken.png")


if __name__ == "__main__":
    main()
