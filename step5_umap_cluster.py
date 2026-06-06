"""
Step 5 — Feature extraction + PCA sanity check + UMAP + HDBSCAN
Focus: 50–500 Hz Welch PSD, per-clip median/std normalization.
"""

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.signal import welch
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
from pathlib import Path
import csv
import datetime

DATASET_DIR = Path(__file__).parent / "karlskrona"
OUT_DIR     = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

SR          = 48000
NPERSEG     = 65536
NOVERLAP    = NPERSEG // 2
FEAT_FMIN   = 50
FEAT_FMAX   = 500
N_GRID      = 256
RMS_GATE    = 0.003

USV_A_START = datetime.time(15, 18, 0)
USV_A_END   = datetime.time(15, 29, 0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path):
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR
    return audio

def clip_rms(audio):
    return float(np.sqrt(np.mean(audio ** 2)))

def parse_dt(stem):
    return datetime.datetime.strptime(stem[2:], "%Y-%m-%d-%H-%M-%S")

def is_usv_a(dt):
    return USV_A_START <= dt.time() <= USV_A_END

def extract_feature(audio):
    """Welch PSD → interpolate to N_GRID points in [FEAT_FMIN, FEAT_FMAX] → normalize."""
    f, P = welch(audio, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP,
                 window="hann", scaling="density")
    Pdb = 10 * np.log10(P + 1e-20)
    mask = (f >= FEAT_FMIN) & (f <= FEAT_FMAX)
    f_crop, Pdb_crop = f[mask], Pdb[mask]

    # Interpolate to uniform grid
    f_grid = np.linspace(FEAT_FMIN, FEAT_FMAX, N_GRID)
    interp = interp1d(f_crop, Pdb_crop, kind="linear", fill_value="extrapolate")
    vec = interp(f_grid)

    # Per-clip normalization: remove distance/level effect
    med = np.median(vec)
    std = np.std(vec)
    if std < 1e-6:
        std = 1.0
    vec = (vec - med) / std
    return vec


# ---------------------------------------------------------------------------
# Step 1 — Feature extraction
# ---------------------------------------------------------------------------

def extract_all(wav_files):
    print(f"Extracting features from {len(wav_files)} clips...")
    features, meta = [], []
    for i, path in enumerate(wav_files, 1):
        audio = load(path)
        r     = clip_rms(audio)
        dt    = parse_dt(path.stem)
        vec   = extract_feature(audio)
        features.append(vec)
        meta.append({
            "filename":  path.name,
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "rms":       round(r, 6),
            "is_usv_a":  is_usv_a(dt),
            "is_active": r >= RMS_GATE,
        })
        if i % 30 == 0 or i == len(wav_files):
            print(f"  [{i:03d}/{len(wav_files)}]")
    return np.array(features, dtype=np.float32), meta


# ---------------------------------------------------------------------------
# Step 2 — PCA sanity check
# ---------------------------------------------------------------------------

def pca_sanity(X, meta, label="all"):
    pca = PCA(n_components=min(20, X.shape[0], X.shape[1]))
    pca.fit(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    print(f"\n--- PCA sanity check ({label}, n={X.shape[0]}) ---")
    for k in [1, 2, 3, 5, 10]:
        if k <= len(cumvar):
            print(f"  PC1–{k:2d}: {cumvar[k-1]:.1f}% variance explained")

    # Plot scree
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(1, len(cumvar)+1), pca.explained_variance_ratio_*100, color="#2563eb", alpha=0.7)
    ax.plot(range(1, len(cumvar)+1), cumvar, color="#dc2626", marker="o", ms=4, lw=1.5)
    ax.axhline(80, color="gray", lw=1, linestyle="--", alpha=0.5)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_title(f"PCA Scree — {label} clips (50–500 Hz features)")
    ax.grid(axis="y", alpha=0.3)
    out = OUT_DIR / f"pca_scree_{label}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Scree plot → {out}")
    return pca


# ---------------------------------------------------------------------------
# Step 3+4 — UMAP + HDBSCAN
# ---------------------------------------------------------------------------

def run_umap_hdbscan(X_active, meta_active, X_bg, meta_bg, metric):
    print(f"\n--- UMAP metric={metric} ---")
    reducer = umap.UMAP(n_neighbors=10, min_dist=0.1, n_components=2,
                        metric=metric, random_state=42)
    emb = reducer.fit_transform(X_active)

    # HDBSCAN on UMAP coords
    clusterer = hdbscan.HDBSCAN(min_cluster_size=5, prediction_data=True)
    labels = clusterer.fit_predict(emb)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    print(f"  HDBSCAN: {n_clusters} clusters, {n_noise} noise points")

    # USV_A membership
    usv_mask = np.array([m["is_usv_a"] for m in meta_active])
    usv_clusters = set(labels[usv_mask])
    print(f"  USV_A clips in clusters: {dict(zip(*np.unique(labels[usv_mask], return_counts=True)))}")
    all_in_one = (len(usv_clusters - {-1}) == 1)
    print(f"  All USV_A in one cluster: {all_in_one}")

    # Cluster contents
    for cl in sorted(set(labels)):
        cl_mask = labels == cl
        cl_meta = [m for m, b in zip(meta_active, cl_mask) if b]
        usv_in_cl = sum(1 for m in cl_meta if m["is_usv_a"])
        name = f"Cluster {cl}" if cl >= 0 else "Noise"
        print(f"  {name}: {cl_mask.sum()} clips  (USV_A: {usv_in_cl})")
        if cl >= 0 and usv_in_cl > 0:
            for m in cl_meta:
                marker = " ← USV_A" if m["is_usv_a"] else ""
                print(f"    {m['timestamp'][11:16]}  rms={m['rms']:.4f}{marker}")

    return emb, labels


# ---------------------------------------------------------------------------
# Step 5 — Visualization
# ---------------------------------------------------------------------------

def plot_umap(emb, labels, meta_active, X_bg, meta_bg, metric, out_path):
    unique_clusters = sorted(set(labels))
    n_clusters = len([c for c in unique_clusters if c >= 0])

    cmap = plt.cm.get_cmap("tab10", max(n_clusters, 1))
    cluster_colors = {c: cmap(i) for i, c in enumerate(c for c in unique_clusters if c >= 0)}
    cluster_colors[-1] = (0.7, 0.7, 0.7, 0.5)  # noise = grey

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_title(f"UMAP (metric={metric}) + HDBSCAN   |   50–500 Hz normalized PSD\n"
                 f"Active clips (RMS≥{RMS_GATE}): n={len(meta_active)}  |  "
                 f"Background (grey dots): n={len(meta_bg)}", fontsize=10)

    # Background clips — project onto same UMAP space not possible without transform,
    # so mark them separately in a corner note
    # (UMAP was fit only on active; bg shown as annotation)
    ax.text(0.01, 0.01,
            f"Background clips (RMS<{RMS_GATE}): {len(meta_bg)} — excluded from UMAP",
            transform=ax.transAxes, fontsize=8, color="gray", va="bottom")

    # Non-USV active points by cluster
    usv_mask = np.array([m["is_usv_a"] for m in meta_active])
    for cl in unique_clusters:
        cl_mask = (labels == cl) & ~usv_mask
        if not cl_mask.any():
            continue
        color = cluster_colors[cl]
        label = f"Cluster {cl}" if cl >= 0 else "Noise/unclassified"
        ax.scatter(emb[cl_mask, 0], emb[cl_mask, 1],
                   c=[color], s=40, alpha=0.7, label=label, zorder=3)

    # USV_A clips — red stars, labelled
    if usv_mask.any():
        ax.scatter(emb[usv_mask, 0], emb[usv_mask, 1],
                   c="red", marker="*", s=220, zorder=5,
                   edgecolors="darkred", linewidths=0.8, label="USV_A")
        for idx in np.where(usv_mask)[0]:
            ts = meta_active[idx]["timestamp"][11:16]
            ax.annotate(ts, (emb[idx, 0], emb[idx, 1]),
                        xytext=(4, 4), textcoords="offset points",
                        fontsize=7, color="darkred", fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    ax.set_xlabel("UMAP dim 1")
    ax.set_ylabel("UMAP dim 2")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)

    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    wav_files = sorted(DATASET_DIR.glob("*.wav"))

    # Step 1: features
    X_all, meta_all = extract_all(wav_files)

    # Step 2: split active / background
    active_mask = np.array([m["is_active"] for m in meta_all])
    bg_mask     = ~active_mask
    X_active    = X_all[active_mask]
    X_bg        = X_all[bg_mask]
    meta_active = [m for m, b in zip(meta_all, active_mask) if b]
    meta_bg     = [m for m, b in zip(meta_all, bg_mask) if b]
    print(f"\nActive clips (RMS≥{RMS_GATE}): {len(meta_active)}")
    print(f"Background clips:              {len(meta_bg)}")
    print(f"USV_A clips in active:         {sum(m['is_usv_a'] for m in meta_active)}")

    # PCA sanity — on active clips
    pca_sanity(X_active, meta_active, label="active")

    # Step 3+4+5: UMAP + HDBSCAN for both metrics
    all_records = []

    for metric in ["cosine", "euclidean"]:
        emb, labels = run_umap_hdbscan(X_active, meta_active, X_bg, meta_bg, metric)
        out_png = OUT_DIR / f"umap_{metric}_hdbscan.png"
        plot_umap(emb, labels, meta_active, X_bg, meta_bg, metric, out_png)

        if metric == "cosine":   # save CSV from cosine run
            for i, m in enumerate(meta_active):
                all_records.append({
                    "filename":        m["filename"],
                    "timestamp":       m["timestamp"],
                    "rms":             m["rms"],
                    "umap_x":          round(float(emb[i, 0]), 4),
                    "umap_y":          round(float(emb[i, 1]), 4),
                    "hdbscan_cluster": int(labels[i]),
                    "is_usv_a":        m["is_usv_a"],
                })
            # append bg
            for m in meta_bg:
                all_records.append({
                    "filename":        m["filename"],
                    "timestamp":       m["timestamp"],
                    "rms":             m["rms"],
                    "umap_x":          None,
                    "umap_y":          None,
                    "hdbscan_cluster": -99,   # background, not embedded
                    "is_usv_a":        m["is_usv_a"],
                })

    csv_path = OUT_DIR / "umap_clusters.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_records[0].keys())
        writer.writeheader()
        writer.writerows(all_records)
    print(f"\nCSV saved → {csv_path}")


if __name__ == "__main__":
    main()
