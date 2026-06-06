"""
Step 2 — Візуалізація кліпів датасету Karlskrona
Для кожного кліпу будує:
  1. Waveform (амплітуда vs час)
  2. STFT spectrogram (log scale, 0–8000 Hz)
  3. LOFAR-style narrowband spectrogram (FFT 16384 samples)

Результати зберігаються в plots/per_clip/<filename>.png
Додатково: overview-панель — LOFAR для всіх 210 кліпів в одному зображенні.
"""

import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import stft as scipy_stft
from pathlib import Path

# --- Config ---
DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR      = Path(__file__).parent / "plots"
PER_CLIP_DIR = OUT_DIR / "per_clip"

SR           = 48000
FREQ_MAX     = 8000          # Hz, верхня межа для відображення
# STFT
STFT_NPERSEG = 2048
STFT_NOVERLAP= 1536
# LOFAR
LOFAR_NFFT   = 16384         # ~341 ms / bin → вузькосмуговий аналіз
LOFAR_NOVERLAP = 12288       # 75% overlap

EPS = 1e-12

PER_CLIP_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR, f"unexpected SR {sr}"
    return audio


def time_axis(audio):
    return np.linspace(0, len(audio) / SR, len(audio))


def compute_stft(audio, nperseg, noverlap):
    f, t, Zxx = scipy_stft(audio, fs=SR, nperseg=nperseg, noverlap=noverlap,
                            window="hann", boundary=None)
    Sdb = 10 * np.log10(np.abs(Zxx) ** 2 + EPS)
    mask = f <= FREQ_MAX
    return t, f[mask], Sdb[mask]


def vrange(Sdb, lo=2, hi=98):
    """Robust colormap range based on percentiles."""
    vmin = np.percentile(Sdb, lo)
    vmax = np.percentile(Sdb, hi)
    return vmin, vmax


# ---------------------------------------------------------------------------
# Per-clip plot
# ---------------------------------------------------------------------------

def plot_clip(path: Path, out_path: Path):
    audio = load(path)
    t_wave = time_axis(audio)

    # STFT
    t_stft, f_stft, Sdb_stft = compute_stft(audio, STFT_NPERSEG, STFT_NOVERLAP)
    # LOFAR
    t_lofar, f_lofar, Sdb_lofar = compute_stft(audio, LOFAR_NFFT, LOFAR_NOVERLAP)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(path.name, fontsize=11, fontweight="bold")
    gs = gridspec.GridSpec(3, 1, hspace=0.45)

    # --- 1. Waveform ---
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(t_wave, audio, color="#2563eb", lw=0.4, rasterized=True)
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Amplitude")
    ax0.set_title("Waveform")
    ax0.set_xlim(0, t_wave[-1])
    ax0.axhline(0, color="k", lw=0.4, alpha=0.4)

    # --- 2. STFT spectrogram ---
    ax1 = fig.add_subplot(gs[1])
    vmin, vmax = vrange(Sdb_stft)
    im1 = ax1.pcolormesh(t_stft, f_stft / 1000, Sdb_stft,
                         shading="auto", cmap="inferno", vmin=vmin, vmax=vmax,
                         rasterized=True)
    fig.colorbar(im1, ax=ax1, label="dB", pad=0.01)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Frequency (kHz)")
    ax1.set_title(f"STFT Spectrogram  (nfft={STFT_NPERSEG}, 0–{FREQ_MAX//1000} kHz)")

    # --- 3. LOFAR ---
    ax2 = fig.add_subplot(gs[2])
    vmin_l, vmax_l = vrange(Sdb_lofar)
    im2 = ax2.pcolormesh(t_lofar, f_lofar / 1000, Sdb_lofar,
                         shading="auto", cmap="viridis", vmin=vmin_l, vmax=vmax_l,
                         rasterized=True)
    fig.colorbar(im2, ax=ax2, label="dB", pad=0.01)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (kHz)")
    ax2.set_title(f"LOFAR-style Narrowband  (nfft={LOFAR_NFFT}, 0–{FREQ_MAX//1000} kHz)")

    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Overview: LOFAR strip for ALL clips (time on X = clip index, freq on Y)
# Each clip → averaged LOFAR spectrum (mean over time) → one column
# ---------------------------------------------------------------------------

def build_overview(wav_files):
    print("Building LOFAR overview panel...")
    spectra = []
    labels  = []

    for path in wav_files:
        audio = load(path)
        _, f_lofar, Sdb_lofar = compute_stft(audio, LOFAR_NFFT, LOFAR_NOVERLAP)
        # mean spectrum per clip (averaged over time frames)
        spectra.append(Sdb_lofar.mean(axis=1))
        labels.append(path.stem[-8:])   # HH-MM-SS

    matrix = np.array(spectra).T   # shape (freq_bins, n_clips)

    fig, ax = plt.subplots(figsize=(24, 6))
    vmin, vmax = vrange(matrix, lo=1, hi=99)
    im = ax.imshow(matrix, aspect="auto", origin="lower",
                   cmap="viridis", vmin=vmin, vmax=vmax,
                   extent=[0, len(wav_files), 0, FREQ_MAX / 1000])
    fig.colorbar(im, ax=ax, label="dB (mean over clip)")
    ax.set_xlabel("Clip index (chronological)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title("LOFAR Overview — mean spectrum per clip (all 210 clips, 0–8 kHz)")

    # X-axis tick labels every 10 clips
    step = 10
    tick_pos = np.arange(0, len(wav_files), step) + 0.5
    tick_lbl = [labels[i] for i in range(0, len(wav_files), step)]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, rotation=45, ha="right", fontsize=7)

    out = OUT_DIR / "lofar_overview_all_clips.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out}")


# ---------------------------------------------------------------------------
# Overview: RMS energy timeline
# ---------------------------------------------------------------------------

def build_rms_timeline(wav_files):
    print("Building RMS energy timeline...")
    rms_vals = []
    labels   = []

    for path in wav_files:
        audio = load(path)
        rms_vals.append(float(np.sqrt(np.mean(audio ** 2))))
        labels.append(path.stem[2:])   # YYYY-MM-DD-HH-MM-SS

    fig, ax = plt.subplots(figsize=(18, 4))
    ax.plot(rms_vals, marker="o", ms=3, lw=1, color="#2563eb")
    ax.set_xlabel("Clip index")
    ax.set_ylabel("RMS amplitude")
    ax.set_title("RMS energy per clip — all 210 clips")
    ax.set_xlim(-1, len(rms_vals))

    step = 10
    ax.set_xticks(range(0, len(labels), step))
    ax.set_xticklabels([labels[i][-8:] for i in range(0, len(labels), step)],
                       rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    out = OUT_DIR / "rms_timeline.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    wav_files = sorted(DATASET_DIR.glob("*.wav"))
    print(f"Found {len(wav_files)} WAV files")

    # --- Per-clip plots ---
    total = len(wav_files)
    for i, path in enumerate(wav_files, 1):
        out_path = PER_CLIP_DIR / (path.stem + ".png")
        if out_path.exists():
            print(f"  [{i:03d}/{total}] skip (exists): {path.name}")
            continue
        plot_clip(path, out_path)
        if i % 10 == 0 or i == total:
            print(f"  [{i:03d}/{total}] {path.name}")

    # --- Overview plots ---
    build_overview(wav_files)
    build_rms_timeline(wav_files)

    print(f"\nDone. Plots saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
