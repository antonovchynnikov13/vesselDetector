# Karlskrona Hydrophone — Acoustic ML Analysis

Underwater acoustic analysis pipeline for the Karlskrona hydrophone dataset.
Goal: classify underwater surface vessels (USV) by acoustic signature using Welch PSD, harmonic detection, UMAP clustering, and AIS-based labelling.

---

## Dataset

| | |
|---|---|
| Location | 56°09'48.8"N 15°33'45.9"E (Baltic Sea, Karlskrona, Sweden) |
| Recording date | 2026-05-07 |
| Time span | 11:38:58 – 17:40:43 CEST (~6h 02m) |
| Files | 210 WAV clips |
| Format | 48 kHz, mono, 24-bit PCM |
| Clip length | ~21.16 s |
| Duty cycle | 1 clip / ~104 s (21 s on / 83 s off) |
| File naming | `8_YYYY-MM-DD-HH-MM-SS.wav` — timestamp is CEST |

AIS reference tracks:
- `SAAB timestamps.xlsx` — 2973 rows, ~1 row/s, raw time is UTC−10h (add +12h to get CEST)
- `Kraken timestamps.xlsx` — 195 rows, ~1 row/9s, time corrected per vessel log

---

## Acoustic Signatures (Analysis Results)

| Vessel | Signature |
|---|---|
| **SAAB** (USV_A) | f₀ = 74.71 Hz + BPF = 118.65 Hz (harmonics ×1, ×2, ×3, ×4) |
| **Kraken** | BPF = 187.50 Hz (harmonics ×1, ×2, ×3, ×4) |

Detection rules: min 3 consecutive harmonics, ±1% frequency tolerance, SNR > 15 dB vs ambient.

---

## Labels (`plots/ais_labels.csv`)

| Label | Count |
|---|---|
| saab | 8 |
| kraken | 9 |
| both | 4 |
| noise | 185 |
| contaminated | 4 |

Contaminated = overlap window between SAAB departure and Kraken arrival (15:19–15:23 and 15:59–16:03 CEST).

---

## Pipeline Scripts

Run in order:

### `step1_sanity_check.py`
Validates all 210 WAV files: sample rate, duration, NaN/Inf/zeros, max amplitude.
All files passed clean.

### `step2_visualize.py`
Per-clip PNG with waveform + STFT spectrogram + LOFAR-style narrowband spectrogram.
Output: `plots/per_clip/`, `plots/lofar_overview_all_clips.png`, `plots/rms_timeline.png`

### `step2b_drone_window.py`
Spectrogram for the confirmed USV window (15:18–15:29 CEST, 6 clips).
Output: `plots/drone_window_15-18_to_15-29.png`

### `step3_tonal_analysis.py`
Welch PSD (nperseg=65536, ~0.73 Hz resolution) + strict harmonic detector.
Run separately for SAAB clips and Kraken clips.
Output: `plots/usv_a_tonal_peaks.png`, `plots/kraken_tonal_peaks.png`, CSVs.

### `step4_usv_detector.py`
Harmonic presence scorer across all 210 clips using SAAB and Kraken BPF signatures.
Output: `plots/usv_a_detection.csv`, `plots/usv_a_detection_timeline.png`

### `step5_umap_cluster.py`
Feature extraction: 50–500 Hz normalized Welch PSD (256-point grid) for active clips (RMS ≥ 0.003 → 70 clips).
PCA scree → UMAP (cosine + euclidean, n_neighbors=10) → HDBSCAN (min_cluster_size=5).
Found 3 clusters. USV_A split between 2 clusters due to SNR variation by distance.
Output: `plots/umap_cosine_hdbscan.png`, `plots/umap_euclidean_hdbscan.png`, `plots/umap_clusters.csv`

### `step6_ais_labels.py`
Cross-references each clip's CEST timestamp window against AIS tracks.
SAAB: speed > 0.3 m/s, min 15 moving rows. Kraken: min 1 moving row (sparse AIS, ~1/9s).
Output: `plots/ais_labels.csv`, `plots/ais_labels_timeline.png`

### `step7_radar_video.py`
30-second MP4 radar demo using real AIS track data.
Bearing-only display (no GPS position): sweep line, target blip, confidence bars, Welch PSD panel.
Speed-up: 130× (65 real minutes → 30s video).
Output: `plots/radar_demo.mp4`

### `step8_avg_spectrogram.py`
Averaged STFT spectrogram across all clips per class (50–750 Hz).
Output: `plots/spectrogram_avg_saab.png`, `plots/spectrogram_avg_kraken.png`

### `step8_individual_spectrograms.py`
Grid of individual clip spectrograms — one panel per clip, shared color scale.
Output: `plots/spectrogram_clips_saab.png`, `plots/spectrogram_clips_kraken.png`

### `step8_pair_avg.py`
Averaged spectrogram from 2 representative clips per class:
- SAAB: 15:18:35 + 15:25:33 CEST
- Kraken: 15:48:06 + 15:58:32 CEST

Output: `plots/spectrogram_saab_pair.png`, `plots/spectrogram_kraken_pair.png`

### `radar_demo2.py`
Standalone radar animation demo (synthetic target).
Target at 45°/1000m, one manoeuvre to 60°/1100m over 12 seconds.
Output: `plots/radar_target.mp4`

---

## Outputs (`plots/`)

| File | Description |
|---|---|
| `ais_labels.csv` | Per-clip labels: saab / kraken / both / noise / contaminated |
| `ais_labels_timeline.png` | Timeline of AIS labels across the 6h recording |
| `ais_distance_timeline.png` | Distance to hydrophone over time (SAAB + Kraken) |
| `umap_cosine_hdbscan.png` | UMAP cosine + HDBSCAN cluster plot |
| `umap_euclidean_hdbscan.png` | UMAP euclidean + HDBSCAN cluster plot |
| `umap_clusters.csv` | Per-clip cluster assignments |
| `usv_a_detection.csv` | Harmonic scorer output (all 210 clips) |
| `usv_a_detection_timeline.png` | Detection score timeline |
| `usv_a_tonal_peaks.png` | Welch PSD with detected harmonics — SAAB |
| `kraken_tonal_peaks.png` | Welch PSD with detected harmonics — Kraken |
| `spectrogram_avg_saab.png` | Averaged spectrogram — SAAB (8 clips) |
| `spectrogram_avg_kraken.png` | Averaged spectrogram — Kraken (9 clips) |
| `spectrogram_clips_saab.png` | Individual clip grid — SAAB |
| `spectrogram_clips_kraken.png` | Individual clip grid — Kraken |
| `spectrogram_saab_pair.png` | Pair-averaged spectrogram — SAAB |
| `spectrogram_kraken_pair.png` | Pair-averaged spectrogram — Kraken |
| `radar_demo.mp4` | 30s radar video with real AIS data |
| `radar_target.mp4` | 12s radar demo animation (synthetic) |
| `per_clip/` | Per-clip PNG: waveform + STFT + LOFAR (210 files) |

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install numpy scipy soundfile matplotlib umap-learn hdbscan openpyxl scikit-learn
```

Requires `ffmpeg` for video rendering (`step7_radar_video.py`, `radar_demo2.py`).

---

## Key Parameters

```python
SR         = 48000
NPERSEG    = 65536   # Welch PSD — ~0.73 Hz resolution
NPERSEG    = 8192    # STFT spectrograms
FMIN, FMAX = 50, 750 # Hz — analysis band

# Harmonic detector
TOL      = 0.01   # ±1% frequency tolerance
MIN_HARM = 3      # minimum consecutive harmonics
MIN_SNR  = 15.0   # dB above ambient

# AIS labelling
SAAB_MIN_ROWS   = 15  # moving rows in clip window (AIS ~1/s)
KRAKEN_MIN_ROWS = 1   # moving rows in clip window (AIS ~1/9s)
```
