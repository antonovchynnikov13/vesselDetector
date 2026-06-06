"""
Порівняння двох інтерпретацій timezone для drone timestamp.
UTC:  13:18:06 – 13:29:06  → кліпи 13-18-40 … 13-27-27
CEST: 15:18:06 – 15:29:06  → кліпи 15-18-35 … 15-27-17
"""

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import stft as scipy_stft
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

SR       = 48000
FREQ_MAX = 8000
EPS      = 1e-12
GAP_S    = 83.0

CLIPS_UTC = [
    "8_2026-05-07-13-18-40.wav",
    "8_2026-05-07-13-20-26.wav",
    "8_2026-05-07-13-22-13.wav",
    "8_2026-05-07-13-23-57.wav",
    "8_2026-05-07-13-25-43.wav",
    "8_2026-05-07-13-27-27.wav",
]

CLIPS_CEST = [
    "8_2026-05-07-15-18-35.wav",
    "8_2026-05-07-15-20-19.wav",
    "8_2026-05-07-15-22-03.wav",
    "8_2026-05-07-15-23-47.wav",
    "8_2026-05-07-15-25-33.wav",
    "8_2026-05-07-15-27-17.wav",
]


def load(name):
    audio, sr = sf.read(DATASET_DIR / name, dtype="float32")
    assert sr == SR
    return audio


def stft_db(audio, nperseg, noverlap):
    f, t, Zxx = scipy_stft(audio, fs=SR, nperseg=nperseg, noverlap=noverlap,
                            window="hann", boundary=None)
    Sdb = 10 * np.log10(np.abs(Zxx) ** 2 + EPS)
    mask = f <= FREQ_MAX
    return t, f[mask], Sdb[mask]


def vrange(S, lo=2, hi=98):
    return np.percentile(S, lo), np.percentile(S, hi)


def build_joined(clips, nperseg, noverlap):
    all_t, all_S, all_f = [], [], None
    cursor = 0.0
    for name in clips:
        audio = load(name)
        t, f, S = stft_db(audio, nperseg, noverlap)
        if all_f is None:
            all_f = f
        all_t.append(t + cursor)
        all_S.append(S)
        cursor += len(audio) / SR + GAP_S
    return np.concatenate(all_t), all_f, np.concatenate(all_S, axis=1)


def build_waveform(clips):
    waves = []
    gap = np.zeros(int(GAP_S * SR), dtype="float32")
    for i, name in enumerate(clips):
        waves.append(load(name))
        if i < len(clips) - 1:
            waves.append(gap)
    audio = np.concatenate(waves)
    return audio, np.linspace(0, len(audio) / SR / 60, len(audio))


def plot_window(clips, label, out_path):
    audio_full, t_wave = build_waveform(clips)

    print(f"  STFT {label}...")
    t_stft, f_stft, S_stft = build_joined(clips, nperseg=2048, noverlap=1536)
    print(f"  LOFAR {label}...")
    t_lofar, f_lofar, S_lofar = build_joined(clips, nperseg=16384, noverlap=12288)

    fig = plt.figure(figsize=(16, 11))
    fig.suptitle(f"Drone window — interpreted as {label}\nClips: {clips[0][2:]} … {clips[-1][2:]}",
                 fontsize=11, fontweight="bold")
    gs = gridspec.GridSpec(3, 1, hspace=0.45)

    # Waveform
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(t_wave, audio_full, lw=0.3, color="#2563eb", rasterized=True)
    cursor = 0.0
    for name in clips:
        dur = len(load(name)) / SR
        ax0.axvspan(cursor / 60, (cursor + dur) / 60, alpha=0.12, color="lime")
        cursor += dur + GAP_S
    ax0.set_xlim(0, t_wave[-1])
    ax0.set_xlabel("Time (min)")
    ax0.set_ylabel("Amplitude")
    ax0.set_title("Waveform")

    # STFT
    ax1 = fig.add_subplot(gs[1])
    vmin, vmax = vrange(S_stft)
    im1 = ax1.pcolormesh(t_stft / 60, f_stft / 1000, S_stft,
                          shading="auto", cmap="inferno", vmin=vmin, vmax=vmax, rasterized=True)
    fig.colorbar(im1, ax=ax1, label="dB", pad=0.01)
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Frequency (kHz)")
    ax1.set_title("STFT Spectrogram  (nfft=2048, 0–8 kHz)")

    # LOFAR
    ax2 = fig.add_subplot(gs[2])
    vmin_l, vmax_l = vrange(S_lofar)
    im2 = ax2.pcolormesh(t_lofar / 60, f_lofar / 1000, S_lofar,
                          shading="auto", cmap="viridis", vmin=vmin_l, vmax=vmax_l, rasterized=True)
    fig.colorbar(im2, ax=ax2, label="dB", pad=0.01)
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("Frequency (kHz)")
    ax2.set_title("LOFAR Narrowband  (nfft=16384, 0–8 kHz)")

    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def main():
    print("=== UTC interpretation ===")
    plot_window(CLIPS_UTC, "UTC (file names = UTC)",
                OUT_DIR / "drone_UTC_13-18_to_13-27.png")

    print("=== CEST interpretation ===")
    plot_window(CLIPS_CEST, "CEST (file names = CEST / UTC+2)",
                OUT_DIR / "drone_CEST_15-18_to_15-27.png")


if __name__ == "__main__":
    main()
