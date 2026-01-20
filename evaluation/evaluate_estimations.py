"""Recompute evaluation metrics for generated stems."""

import argparse
import os
from itertools import chain, repeat
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from museval.metrics import bss_eval_sources_framewise
from tqdm.contrib.concurrent import process_map
import torch
from torchmetrics.functional.audio.sdr import scale_invariant_signal_distortion_ratio


EPS = 1e-10
DEFAULT_CHUNK_SIZE = 44100  # 1 second at 44.1 kHz
STEM_ORDER = [
    "violin",
    "viola",
    "cello",
    "bass",
    "flute",
    "oboe",
    "clarinet",
    "bassoon",
    "coranglais",
    "piccolo",
    "horn",
    "trumpet",
    "trombone",
    "tuba",
    "timpani",
    "untunedpercussion",
    "harp",
]

def sanitize_model_name(model_id: str) -> str:
    return model_id.replace("/", "_").replace(":", "_")


def get_song_paths(audio_path: Path) -> list[Path]:
    return sorted(p for p in audio_path.iterdir() if p.is_dir())


def _mono_chunk(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    return np.mean(x, axis=1, dtype=np.float32)


def _samplerate(path: Path) -> int:
    with sf.SoundFile(path, mode="r") as handle:
        return handle.samplerate


def _length_frames(path: Path) -> int:
    with sf.SoundFile(path, mode="r") as handle:
        return len(handle)


def _snr_stream(est_path: Path, gt_path: Path, chunk_size: int) -> float:
    sum_gt2 = 0.0
    sum_err2 = 0.0

    with sf.SoundFile(est_path, "r") as fe, sf.SoundFile(gt_path, "r") as fg:
        min_len = min(len(fe), len(fg))
        remaining = min_len
        fe.seek(0)
        fg.seek(0)
        while remaining > 0:
            read_n = min(chunk_size, remaining)
            est = _mono_chunk(fe.read(read_n, dtype="float32", always_2d=False))
            gt = _mono_chunk(fg.read(read_n, dtype="float32", always_2d=False))
            n = min(len(est), len(gt))
            if n == 0:
                break
            est = est[:n]
            gt = gt[:n]

            err = gt - est
            sum_gt2 += float(np.dot(gt, gt))
            sum_err2 += float(np.dot(err, err))
            remaining -= n

    return 10.0 * np.log10((sum_gt2 + EPS) / (sum_err2 + EPS))

def safe_signal_distortion_ratio(
    preds: np.ndarray, target: np.ndarray, zero_mean: bool = True
) -> np.ndarray:
    try:
        return scale_invariant_signal_distortion_ratio(torch.tensor(preds), torch.tensor(target), zero_mean=zero_mean)
    except np.linalg.LinAlgError:
        # Handle singular matrix case by returning NaN
        batch_size = preds.shape[0] if preds.ndim > 1 else 1
        return np.full((batch_size,), np.nan, dtype=preds.dtype)

def _sdr(est_path: Path, gt_path: Path) -> float:
    est, sr_e = sf.read(est_path, dtype="float32", always_2d=False)
    gt, sr_g = sf.read(gt_path, dtype="float32", always_2d=False)

    if est.ndim > 1:
        est = np.mean(est, axis=1, dtype=np.float32)
    if gt.ndim > 1:
        gt = np.mean(gt, axis=1, dtype=np.float32)

    n_samples = min(len(est), len(gt))
    if n_samples <= 0:
        print(f"Warning: no overlapping samples for SDR computation between {est_path} and {gt_path}")
        return float("nan"), float("nan")
    est = est[:n_samples]
    gt = gt[:n_samples]

    window = max(1, int(round(sr_e * 1.0)))
    hop = window

    reference = gt.reshape(1, -1)
    estimate = est.reshape(1, -1)

    if np.max(estimate) <= 1e-3:
        if np.max(reference) <= 1e-3:
            print(f"Info: silent estimate and ground truth for SDR computation: {est_path}")
            return float("nan"), float("nan")
        else:
            return float("-inf"), float("-inf")

    sdr, _, _, _ = bss_eval_sources_framewise(
        reference_sources=reference,
        estimated_sources=estimate,
        window=window,
        hop=hop,
    )
    si_sdr = safe_signal_distortion_ratio(estimate, reference)

    if sdr.size == 0 or si_sdr.size == 0:
        print(f"Warning: SDR computation failed for {est_path} and {gt_path}")
        return float("nan"), float("nan")
    return float(np.nanmedian(sdr[0])), float(si_sdr.item())


def _dbrms_from_sum(sum_sq: float, total_frames: int) -> float:
    return 10.0 * np.log10((sum_sq + EPS) / (float(total_frames) + EPS))


def get_result_for_stem(
    audio_root: Path,
    ground_truth_root: Path,
    song_name: str,
    stem: str,
    chunk_size: int,
) -> dict:
    est_path = audio_root / song_name / stem
    gt_path = ground_truth_root / song_name / stem.replace(".wav", ".flac")
    orig_path = ground_truth_root / song_name / "mixture.flac"

    if not est_path.exists():
        raise FileNotFoundError(f"Estimated file not found: {est_path}")
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
    if not orig_path.exists():
        raise FileNotFoundError(f"Original file not found: {orig_path}")

    sr_est = _samplerate(est_path)
    sr_gt = _samplerate(gt_path)
    sr_orig = _samplerate(orig_path)
    if sr_est != sr_gt:
        raise ValueError(
            f"Sample rate mismatch for {song_name} {stem}: {sr_est} vs {sr_gt}"
        )
    if sr_est != sr_orig:
        raise ValueError(
            f"Sample rate mismatch for {song_name} mixture: {sr_est} vs {sr_orig}"
        )

    total_frames = min(
        _length_frames(est_path),
        _length_frames(gt_path),
        _length_frames(orig_path),
    )
    if total_frames <= 0:
        raise ValueError(f"Empty audio for {song_name} {stem}")

    snr_full = _snr_stream(est_path, gt_path, chunk_size)
    sdr_full, si_sdr_full = _sdr(est_path, gt_path)
    snr_orig = _snr_stream(orig_path, gt_path, chunk_size)
    sdr_orig, si_sdr_orig = _sdr(orig_path, gt_path)
    
    if np.isnan(sdr_full):
        print(f"Warning: SDR is NaN for {song_name} {stem}")

    sum_gt2 = 0.0
    sum_est2 = 0.0
    frames_acc = 0

    with sf.SoundFile(est_path, "r") as fe, sf.SoundFile(gt_path, "r") as fg:
        remaining = min(len(fe), len(fg), total_frames)
        fe.seek(0)
        fg.seek(0)
        while remaining > 0:
            read_n = min(chunk_size, remaining)
            est = _mono_chunk(fe.read(read_n, dtype="float32", always_2d=False))
            gt = _mono_chunk(fg.read(read_n, dtype="float32", always_2d=False))
            n = min(len(est), len(gt))
            if n == 0:
                break
            est = est[:n]
            gt = gt[:n]

            sum_gt2 += float(np.dot(gt, gt))
            sum_est2 += float(np.dot(est, est))
            frames_acc += n
            remaining -= n

    target_dbrms = _dbrms_from_sum(sum_gt2, frames_acc)
    est_dbrms = _dbrms_from_sum(sum_est2, frames_acc)

    return {
        "song": song_name,
        "stem": stem.replace(".wav", "").replace(".flac", ""),
        "snr": float(snr_full),
        "sdr": float(sdr_full),
        "si_sdr": float(si_sdr_full),
        "snr_orig": float(snr_orig),
        "sdr_orig": float(sdr_orig),
        "si_sdr_orig": float(si_sdr_orig),
        "target_dbrms": float(target_dbrms),
        "est_dbrms": float(est_dbrms),
        "dbdiff": float(est_dbrms - target_dbrms),
    }


def get_results_for_song(
    song_path: Path,
    audio_root: Path,
    ground_truth_root: Path,
    chunk_size: int,
) -> list[dict]:
    stems = [stem for stem in os.listdir(song_path) if stem.endswith((".wav", ".flac"))]
    results = []
    for stem in stems:
        try:
            result = get_result_for_stem(audio_root, ground_truth_root, song_path.name, stem, chunk_size)
            results.append(result)
        except Exception as e:
            print(f"Error processing stem {stem} in song {song_path.name}: {e}")
    snrs = [r["snr"] for r in results if np.isfinite(r["snr"])]
    sdrs = [r["sdr"] for r in results if np.isfinite(r["sdr"])]
    median_snr = np.nanmedian(snrs) if snrs else float("nan")
    median_sdr = np.nanmedian(sdrs) if sdrs else float("-inf")
    print(
        f"Processed {song_path.name} with {len(stems)} stems and median SNR {median_snr:.2f}dB and median SDR {median_sdr:.2f}dB"
    )
    return results


def get_mean_snr(df: pd.DataFrame) -> float:
    per_stem_mean = df.groupby("stem")["snr"].mean()
    return float(per_stem_mean.mean())

def get_median_snr(df: pd.DataFrame) -> float:
    per_stem_median = df.groupby("stem")["snr"].median()
    return float(per_stem_median.median())

def get_median_snr_per_stem(df: pd.DataFrame) -> pd.Series:
    return df.groupby("stem")["snr"].median()

PLOT_TITLE_SIZE = 22
PLOT_LABEL_SIZE = 18
PLOT_TICK_SIZE = 16
PLOT_LEGEND_SIZE = 16

def plot_snr_distribution(df: pd.DataFrame, model_key: str, results_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    df.boxplot(column="snr", by="stem", grid=True, vert=False, ax=ax)

    median_snr_orig_per_stem = df.groupby("stem")["snr_orig"].median()
    stems = median_snr_orig_per_stem.index.tolist()
    y_positions = range(1, len(stems) + 1)

    for y_pos, stem in zip(y_positions, stems):
        median_val = median_snr_orig_per_stem[stem]
        ax.plot(
            median_val,
            y_pos,
            "ro",
            markersize=10,
            markeredgewidth=2.0,
            markerfacecolor="none",
            markeredgecolor="red",
            label="Original SNR (median)" if y_pos == 1 else "",
        )

    ax.set_title(f"SNR per Stem for Model {model_key}", fontsize=PLOT_TITLE_SIZE)
    fig.suptitle("")
    ax.set_ylabel("Stem", fontsize=PLOT_LABEL_SIZE)
    ax.set_xlabel("SNR (dB)", fontsize=PLOT_LABEL_SIZE)
    ax.set_xlim(-20, 15)
    ax.tick_params(axis="both", labelsize=PLOT_TICK_SIZE)
    if stems:
        ax.legend(fontsize=PLOT_LEGEND_SIZE)
    fig.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / f"snr_distribution_{model_key}.png")
    plt.close(fig)


def get_mean_sdr(df: pd.DataFrame) -> float:
    per_stem_mean = df.groupby("stem")["sdr"].mean()
    return float(per_stem_mean.mean())

def get_median_sdr(df: pd.DataFrame) -> float:
    per_stem_median = df.groupby("stem")["sdr"].median()
    return float(per_stem_median.median())

def get_median_sdr_per_stem(df: pd.DataFrame) -> pd.Series:
    value = df.groupby("stem")["sdr"].median().apply(lambda x: float("-inf") if np.isnan(x) else x)
    return value

def get_median_si_sdr_per_stem(df: pd.DataFrame) -> pd.Series:
    value = df.groupby("stem")["si_sdr"].median().apply(lambda x: float("-inf") if np.isnan(x) else x)
    return value

def get_mean_si_sdr(df: pd.DataFrame) -> float:
    per_stem_mean = df.groupby("stem")["si_sdr"].mean()
    return float(per_stem_mean.mean())

def get_median_si_sdr(df: pd.DataFrame) -> float:
    per_stem_median = df.groupby("stem")["si_sdr"].median()
    return float(per_stem_median.median())

def plot_sdr_distribution(df: pd.DataFrame, model_key: str, results_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 12))
    df.boxplot(column="sdr", by="stem", grid=True, vert=False, ax=ax)

    median_sdr_orig_per_stem = df.groupby("stem")["sdr_orig"].median()
    stems = median_sdr_orig_per_stem.index.tolist()
    y_positions = range(1, len(stems) + 1)

    for y_pos, stem in zip(y_positions, stems):
        median_val = median_sdr_orig_per_stem[stem]
        ax.plot(
            median_val,
            y_pos,
            "ro",
            markersize=10,
            markeredgewidth=2.0,
            markerfacecolor="none",
            markeredgecolor="red",
            label="Original SDR (median)" if y_pos == 1 else "",
        )

    ax.set_title(f"SDR per Stem for Model {model_key}", fontsize=PLOT_TITLE_SIZE)
    fig.suptitle("")
    ax.set_ylabel("Stem", fontsize=PLOT_LABEL_SIZE)
    ax.set_xlabel("SDR (dB)", fontsize=PLOT_LABEL_SIZE)
    ax.set_xlim(-20, 15)
    ax.tick_params(axis="both", labelsize=PLOT_TICK_SIZE)
    if stems:
        ax.legend(fontsize=PLOT_LEGEND_SIZE)
    fig.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / f"sdr_distribution_{model_key}.png")
    plt.close(fig)


def plot_dbrms_boxplots(df: pd.DataFrame, model_key: str, results_dir: Path) -> None:
    stems_available = [stem for stem in STEM_ORDER if stem in df["stem"].unique()]
    if not stems_available:
        print(f"Warning: no dBRMS data available for boxplot for {model_key}.")
        return

    box_data: list[pd.Series] = []
    positions: list[float] = []
    colors: list[str] = []
    centers: list[float] = []
    x_offset = 0.35

    for idx, stem in enumerate(stems_available):
        stem_df = df[df["stem"] == stem]
        est_vals = stem_df["est_dbrms"].dropna()
        target_vals = stem_df["target_dbrms"].dropna()
        if est_vals.empty and target_vals.empty:
            continue

        center = float(idx * 3)
        centers.append(center)
        if not est_vals.empty:
            box_data.append(est_vals)
            positions.append(center - x_offset)
            colors.append("#1f77b4")
        if not target_vals.empty:
            box_data.append(target_vals)
            positions.append(center + x_offset)
            colors.append("#ff7f0e")

    if not box_data:
        print(f"Warning: dBRMS values missing for boxplot for {model_key}.")
        return

    fig, ax = plt.subplots(figsize=(16, 10))
    boxplot = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        manage_ticks=False,
    )

    for patch, color in zip(boxplot["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    for median in boxplot["medians"]:
        median.set_color("black")

    ax.set_xticks(centers)
    ax.set_xticklabels(stems_available, rotation=45, ha="right", fontsize=PLOT_TICK_SIZE)
    ax.tick_params(axis="y", labelsize=PLOT_TICK_SIZE)
    ax.set_ylabel("dBRMS (dB)", fontsize=PLOT_LABEL_SIZE)
    ax.set_ylim(-180, 0)
    ax.set_xlabel("Stem", fontsize=PLOT_LABEL_SIZE)
    ax.set_title(f"dBRMS Distribution per Stem for Model {model_key}", fontsize=PLOT_TITLE_SIZE)

    legend_handles = [
        Patch(facecolor="#1f77b4", alpha=0.6, label="Estimate dBRMS"),
        Patch(facecolor="#ff7f0e", alpha=0.6, label="Target dBRMS"),
    ]
    ax.legend(handles=legend_handles, loc="best", fontsize=PLOT_LEGEND_SIZE)
    fig.tight_layout()

    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / f"dbrms_grouped_{model_key}.png")
    plt.close(fig)

def plot_si_sdr_over_polyphony(df: pd.DataFrame, model_key: str, results_dir: Path) -> None:
    polyphony_counts = df.groupby("song")["stem"].nunique()
    si_sdr_by_polyphony: dict[int, list[float]] = {}
    for song, group in df.groupby("song"):
        polyphony = polyphony_counts[song]
        si_sdr_scores = group["si_sdr"].dropna().tolist()
        if polyphony not in si_sdr_by_polyphony:
            si_sdr_by_polyphony[polyphony] = []
        si_sdr_by_polyphony[polyphony].extend(si_sdr_scores)
    polyphony_levels = sorted(si_sdr_by_polyphony.keys())
    # Add missing polyphony levels with empty lists
    for level in range(1, max(polyphony_levels) + 1):
        if level not in si_sdr_by_polyphony:
            si_sdr_by_polyphony[level] = []
            polyphony_levels.append(level)
    polyphony_levels = sorted(polyphony_levels)
    # Draw boxplots
    fig, ax = plt.subplots(figsize=(10, 6))
    box_data = [si_sdr_by_polyphony[level] for level in polyphony_levels]
    ax.boxplot(box_data, positions=polyphony_levels, widths=0.6, patch_artist=True)
    ax.set_xlabel("Polyphony Level (Number of Stems)", fontsize=PLOT_LABEL_SIZE)
    ax.set_ylabel("SI-SDR (dB)", fontsize=PLOT_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=PLOT_TICK_SIZE)
    fig.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / f"si_sdr_vs_polyphony_{model_key}.png")
    plt.close(fig)

def get_mean_original_snr(df: pd.DataFrame) -> float:
    per_stem_mean = df.groupby("stem")["snr_orig"].mean()
    return float(per_stem_mean.mean())


def get_median_original_snr_per_stem(df: pd.DataFrame) -> pd.Series:
    return df.groupby("stem")["snr_orig"].median()

def get_mean_original_sdr(df: pd.DataFrame) -> float:
    per_stem_mean = df.groupby("stem")["sdr_orig"].mean()
    return float(per_stem_mean.mean())

def get_median_original_sdr(df: pd.DataFrame) -> float:
    return float(df["sdr_orig"].median())

def get_median_original_sdr_per_stem(df: pd.DataFrame) -> pd.Series:
    return df.groupby("stem")["sdr_orig"].median()

def get_mean_original_si_sdr(df: pd.DataFrame) -> float:
    per_stem_mean = df.groupby("stem")["si_sdr_orig"].mean()
    return float(per_stem_mean.mean())

def get_median_original_si_sdr(df: pd.DataFrame) -> float:
    per_stem_median = df.groupby("stem")["si_sdr_orig"].median()
    return float(per_stem_median.median())

def get_median_original_si_sdr_per_stem(df: pd.DataFrame) -> pd.Series:
    return df.groupby("stem")["si_sdr_orig"].median()


def _sort_by_stem(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["stem"] = pd.Categorical(df["stem"], categories=STEM_ORDER, ordered=True)
    return df.sort_values(["stem", "song"]).reset_index(drop=True)


def evaluate_model(
    model_id: str,
    version: str,
    estimated_root: Path,
    ground_truth_root: Path,
    results_dir: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    skip_existing: bool = True,
    max_workers: int = 16,
) -> pd.DataFrame:
    model_key = sanitize_model_name(model_id)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    eval_csv = results_dir / f"evaluation_{model_key}.csv"
    summary_csv = results_dir / f"evaluation_summary_{model_key}.csv"
    snr_png = results_dir / f"snr_distribution_{model_key}.png"
    sdr_png = results_dir / f"sdr_distribution_{model_key}.png"
    dbrms_png = results_dir / f"dbrms_grouped_{model_key}.png"

    if (
        skip_existing
        and eval_csv.exists()
        and summary_csv.exists()
        and snr_png.exists()
        and sdr_png.exists()
        and dbrms_png.exists()
    ):
        print(f"Skipping evaluation for {model_id}; artifacts already present.")
        return pd.read_csv(eval_csv)
    
    if eval_csv.exists():
        print(f"Warning: eval CSV exists but summary CSV missing for {model_id}. Recomputing summary.")
        df = pd.read_csv(eval_csv)
    else:
        audio_path = Path(estimated_root) / model_id / "lightning_logs" / version / "audio"
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio directory not found for model {model_id}: {audio_path}")

        song_paths = get_song_paths(audio_path)
        if not song_paths:
            raise ValueError(f"No song folders found in {audio_path}")

        print(f"Evaluating {len(song_paths)} songs for {model_id} ({version}).")

        if max_workers and max_workers > 1:
            song_results = process_map(
                get_results_for_song,
                song_paths,
                repeat(audio_path, len(song_paths)),
                repeat(Path(ground_truth_root), len(song_paths)),
                repeat(chunk_size, len(song_paths)),
                desc=f"Evaluating {model_id}",
                max_workers=max_workers,
            )
        else:
            song_results = [
                get_results_for_song(path, audio_path, Path(ground_truth_root), chunk_size)
                for path in song_paths
            ]

        all_results = list(chain.from_iterable(song_results))
        df = pd.DataFrame(all_results)
        df.to_csv(eval_csv, index=False)
        print(f"Saved evaluation results to {eval_csv}.")

    median_snr = get_median_snr_per_stem(df).reindex(STEM_ORDER)
    median_snr_orig = get_median_original_snr_per_stem(df).reindex(STEM_ORDER)
    median_sdr = get_median_sdr_per_stem(df).reindex(STEM_ORDER)
    median_sdr_orig = get_median_original_sdr_per_stem(df).reindex(STEM_ORDER)

    df_summary = pd.DataFrame(
        {
            "mean_snr": [get_mean_snr(df)],
            "median_snr": [get_median_snr(df)],
            **{f"median_snr_{stem}": [median_snr.get(stem, np.nan)] for stem in STEM_ORDER},
            "mean_snr_orig": [get_mean_original_snr(df)],
            **{
                f"median_snr_orig_{stem}": [median_snr_orig.get(stem, np.nan)]
                for stem in STEM_ORDER
            },
            "mean_sdr": [get_mean_sdr(df)],
            "median_sdr": [get_median_sdr(df)],
            **{f"median_sdr_{stem}": [median_sdr.get(stem, np.nan)] for stem in STEM_ORDER},
            "mean_sdr_orig": [get_mean_original_sdr(df)],
            **{
                f"median_sdr_orig_{stem}": [median_sdr_orig.get(stem, np.nan)]
                for stem in STEM_ORDER
            },
            "mean_si_sdr": [get_mean_si_sdr(df)],
            "median_si_sdr": [get_median_si_sdr(df)],
            **{f"median_si_sdr_{stem}": [get_median_si_sdr_per_stem(df).get(stem, np.nan)] for stem in STEM_ORDER},
            "mean_si_sdr_orig": [get_mean_original_si_sdr(df)],
            "median_si_sdr_orig": [get_median_original_si_sdr(df)],
            **{
                f"median_si_sdr_orig_{stem}": [get_median_original_si_sdr_per_stem(df).get(stem, np.nan)]
                for stem in STEM_ORDER
            },
        }
    )
    df_summary.to_csv(summary_csv, index=False)
    print(f"Saved evaluation summary to {summary_csv}.")

    df_sorted = _sort_by_stem(df)
    plot_snr_distribution(df_sorted, model_key, results_dir)
    plot_sdr_distribution(df_sorted, model_key, results_dir)
    plot_dbrms_boxplots(df_sorted, model_key, results_dir)
    plot_si_sdr_over_polyphony(df_sorted, model_key, results_dir)
    return df_sorted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate separation metrics for a model.")
    parser.add_argument("model_id", help="Model identifier (e.g. synth-orchestra:v2)")
    parser.add_argument("version", help="Lightning version folder (e.g. version_0)")
    parser.add_argument(
        "--estimated-root",
        default="/home/alan1/query-bandit-synth/logs/e2e/inference-d/gebit-org/wandb-registry-model",
        help="Root directory containing model outputs.",
    )
    parser.add_argument(
        "--ground-truth-root",
        default="/home/alan1/synth-orch-data/data/MSynthSOD",
        help="Ground-truth audio root.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory where evaluation artifacts are stored.",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--no-skip", action="store_true", help="Force recomputation even if files exist.")
    parser.add_argument("--max-workers", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_model(
        model_id=args.model_id,
        version=args.version,
        estimated_root=Path(args.estimated_root),
        ground_truth_root=Path(args.ground_truth_root),
        results_dir=Path(args.results_dir),
        chunk_size=args.chunk_size,
        skip_existing=not args.no_skip,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()


