"""Create MP3 snippets for qualitative evaluation."""

import argparse
import os
from pathlib import Path
from typing import Iterable, Optional

import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
from functools import partial
import numpy as np

DEFAULT_SELECTED_SONGS = [
    "symphony_1_2_orch",
    "renaissance_suite_4_orch",
    "esclavos_felices_orch",
    "art_of_fugue_contrapunctum_3_orch",
    "notebook_suite_little_pieces_2_orch",
    "suite_2_1067_3_orch",
    "ave_maria_orch",
    "divertimento_270_1_orch",
    "piano_concerto_61_2-3_orch",
    "symphony_092_3_orch",
    "symphony_094_1_orch",
    "symphony_088_1_orch",
]

DEFAULT_STRINGS_SELECTED_SONGS = [
    "symphony_1_2_orch",
    "esclavos_felices_orch",
    "symphonic_variations_1-19_orch",
    "symphony_091_3_orch",
    "glagolitic_mass_1_orch",
    "slavonic_dances_46_5_orch",
]


def sanitize_model_name(model_id: str) -> str:
    return model_id.replace("/", "_").replace(":", "_")


def convert_to_mp3(input_path: Path, mp3_path: Path, peak_dbfs: float) -> None:
    data, sr = sf.read(str(input_path))
    if np.max(np.abs(data)) < 1e-5:
        peak_normalized_audio = data
    else:
        try:
            peak_normalized_audio = pyln.normalize.peak(data, peak_dbfs)
        except Exception:
            peak_normalized_audio = data
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(mp3_path), peak_normalized_audio, sr, format="MP3")


def _paired_ground_truth_path(
    ground_truth_root: Path, song_name: str, stem: str
) -> Optional[Path]:
    candidate = ground_truth_root / song_name / stem
    if candidate.exists():
        return candidate
    if stem.endswith(".wav"):
        alt = ground_truth_root / song_name / stem.replace(".wav", ".flac")
        if alt.exists():
            return alt
    return None


def extract_song_examples(
    audio_root: Path,
    ground_truth_root: Path,
    song_name: str,
    song_output_dir: Path,
    *,
    peak_dbfs: float = -1.0,
    skip_existing: bool = True,
) -> None:
    stems_dir = audio_root / song_name
    if not stems_dir.exists():
        print(f"Warning: estimated stems missing for {song_name}; skipping.")
        return

    stems = sorted(
        stem
        for stem in os.listdir(stems_dir)
        if stem.endswith((".wav", ".flac"))
    )

    if skip_existing and song_output_dir.exists() and any(song_output_dir.glob("*_est.mp3")):
        #print(f"Skipping {song_name}; examples already extracted.")
        return

    for stem in tqdm(stems, desc=f"Converting {song_name}", leave=False):
        est_path = stems_dir / stem
        gt_path = _paired_ground_truth_path(ground_truth_root, song_name, stem)
        if gt_path is None:
            continue
        stem_key = Path(stem).stem
        est_mp3 = song_output_dir / f"{stem_key}_est.mp3"
        gt_mp3 = song_output_dir / f"{stem_key}_gt.mp3"
        if not est_mp3.exists() or not skip_existing:
            convert_to_mp3(est_path, est_mp3, peak_dbfs)
        if not gt_mp3.exists() or not skip_existing:
            convert_to_mp3(gt_path, gt_mp3, peak_dbfs)

    mixture_src = ground_truth_root / song_name / "mixture.flac"
    if mixture_src.exists():
        mixture_mp3 = song_output_dir / "mixture.mp3"
        if not mixture_mp3.exists() or not skip_existing:
            convert_to_mp3(mixture_src, mixture_mp3, peak_dbfs)


def extract_examples_for_model(
    model_id: str,
    version: str,
    estimated_root: Path,
    ground_truth_root: Path,
    output_root: Path,
    selected_songs: Iterable[str],
    *,
    peak_dbfs: float = -1.0,
    skip_existing: bool = True,
) -> None:
    model_key = sanitize_model_name(model_id)
    estimated_root = Path(estimated_root)
    ground_truth_root = Path(ground_truth_root)
    output_root = Path(output_root)

    audio_root = estimated_root / model_id / "lightning_logs" / version / "audio"
    if not audio_root.exists():
        raise FileNotFoundError(f"Audio directory not found for model {model_id}: {audio_root}")

    model_output_dir = output_root / model_key
    model_output_dir.mkdir(parents=True, exist_ok=True)

    for song in selected_songs:
        extract_song_examples(
            audio_root,
            ground_truth_root,
            song,
            model_output_dir / song,
            peak_dbfs=peak_dbfs,
            skip_existing=skip_existing,
        )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract MP3 examples for qualitative review.")
    parser.add_argument("model_id")
    parser.add_argument("version")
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
        "--output-root",
        default="/home/alan1/query-bandit-synth/evaluation/extracted_examples",
        help="Directory where MP3 examples are stored.",
    )
    parser.add_argument(
        "--songs",
        nargs="*",
        default=None,
        help="Optional list of song folder names to extract.",
    )
    parser.add_argument("--peak-dbfs", type=float, default=-1.0)
    parser.add_argument("--no-skip", action="store_true", help="Recreate MP3s even if they exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    songs = args.songs if args.songs else DEFAULT_SELECTED_SONGS
    extract_examples_for_model(
        model_id=args.model_id,
        version=args.version,
        estimated_root=Path(args.estimated_root),
        ground_truth_root=Path(args.ground_truth_root),
        output_root=Path(args.output_root),
        selected_songs=songs,
        peak_dbfs=args.peak_dbfs,
        skip_existing=not args.no_skip,
    )


if __name__ == "__main__":
    main()


