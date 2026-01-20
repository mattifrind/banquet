"""Unified evaluation pipeline driven by a JSON configuration file.

Expected configuration format (JSON):

{
  "estimated_root": "/path/to/estimates",
  "ground_truth_root": "/path/to/ground-truth",
  "results_dir": "/path/to/results",
  "examples_root": "/path/to/examples",
  "report_prefix": "combined_results",
  "chunk_size": 44100,
  "max_workers": 16,
  "peak_dbfs": -1.0,
  "default_songs": ["song_a", "song_b"],
  "force_eval": false,
  "force_extract": false,
  "force_report": false,
  "models": [
    {
      "id": "synth-orchestra:v2",
      "version": "version_0",
      "label": "SynthBanquet:v2",
      "description": "Custom PaSST",
      "songs": ["song_a"],
      "include_original": true,
      "extract_examples": true,
      "peak_dbfs": -1.5,
      "config_test_path": "/path/to/config_test.yml",
    }
  ],
  "summaries": [
    {
      "label": "Baseline",
      "csv": "evaluation/results/evaluation_summary_baseline.csv",
      "description": "Reference system",
      "include_original": false
    }
  ]
}

Only the "models" field is required; all other entries fall back to sensible defaults.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from sympy import pprint

from evaluate_estimations import (
    DEFAULT_CHUNK_SIZE,
    evaluate_model,
    sanitize_model_name,
)
from extract_examples import (
    DEFAULT_SELECTED_SONGS,
    extract_examples_for_model,
)
from print_results import SummaryConfig as ReportSummaryConfig, generate_reports
import traceback
import os
import subprocess


DEFAULT_PIPELINE_CONFIG_PATH = Path("/home/alan1/query-bandit-synth/evaluation/config.json")
DEFAULT_CONFIG_PATH = Path("banquet/expt/synth-sod/test/orchestra-test.yml")
DEFAULT_CONFIG_PATHS = {
    Path("banquet/expt/synth-sod/test/orchestra-test.yml"): 112,
    Path("banquet/expt/synth-sod/test/orchestra-test-standard-passt.yml"): 112,
    Path("banquet/expt/synth-sod/test/orchestra-synthpasst-beethoven.yml"): 2,
    Path("banquet/expt/synth-sod/test/orchestra-standardpasst-beethoven.yml"): 2,
}
DEFAULT_ESTIMATED_ROOT = Path(
    "/home/alan1/query-bandit-synth/logs/e2e/inference-d/gebit-org/wandb-registry-model"
)
DEFAULT_GROUND_TRUTH_ROOT = Path("/home/alan1/synth-orch-data/data/MSynthSOD")
DEFAULT_RESULTS_DIR = Path("/home/alan1/query-bandit-synth/evaluation/results")
DEFAULT_EXAMPLES_ROOT = Path("/home/alan1/query-bandit-synth/evaluation/extracted_examples")


def _boolean(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _string_list(raw: Any) -> Optional[List[str]]:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [token.strip() for token in raw.split("|")]
    elif isinstance(raw, list):
        items = []
        for entry in raw:
            if entry is None:
                continue
            if isinstance(entry, str):
                token = entry.strip()
                if token:
                    items.append(token)
            else:
                items.append(str(entry))
    else:
        items = [str(raw)]
    cleaned = [item for item in items if item]
    return cleaned or None


@dataclass
class ModelConfig:
    model_id: str
    version: str = "version_0"
    label: Optional[str] = None
    description: str = ""
    songs: Optional[List[str]] = None
    include_original: bool = False
    extract_examples: bool = True
    peak_dbfs: Optional[float] = None
    config_test_path: Optional[Path] = DEFAULT_CONFIG_PATH

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        if "id" not in data and "model" not in data:
            raise ValueError(f"Model entry requires an 'id' field: {data}")
        model_id = (data.get("id") or data.get("model"))
        version = str(data.get("version", "version_0"))
        label = data.get("label")
        description = str(data.get("description", ""))
        songs = _string_list(data.get("songs"))
        include_original = _boolean(data.get("include_original"))
        extract_examples = _boolean(data.get("extract_examples"), True)
        peak_dbfs = data.get("peak_dbfs")
        config_test_path = data.get("config_test_path")
        if peak_dbfs is not None:
            peak_dbfs = float(peak_dbfs)
        return cls(
            model_id=str(model_id),
            version=version,
            label=str(label) if label is not None else None,
            description=description,
            songs=songs,
            include_original=include_original,
            extract_examples=extract_examples,
            peak_dbfs=peak_dbfs,
            config_test_path=Path(config_test_path) if config_test_path is not None else None,
        )


@dataclass
class ExtraSummaryConfig:
    label: str
    csv: Path
    description: str = ""
    include_original: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtraSummaryConfig":
        if "label" not in data or "csv" not in data:
            raise ValueError(f"Summary entry requires 'label' and 'csv': {data}")
        label = str(data["label"])
        csv_path = Path(data["csv"])
        description = str(data.get("description", ""))
        include_original = _boolean(data.get("include_original"))
        return cls(label=label, csv=csv_path, description=description, include_original=include_original)


@dataclass
class PipelineConfig:
    estimated_root: Path = DEFAULT_ESTIMATED_ROOT
    ground_truth_root: Path = DEFAULT_GROUND_TRUTH_ROOT
    results_dir: Path = DEFAULT_RESULTS_DIR
    examples_root: Path = DEFAULT_EXAMPLES_ROOT
    report_prefix: str = "combined_results"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    config_test_path: Path = DEFAULT_CONFIG_PATH
    max_workers: int = 16
    peak_dbfs: float = -1.0
    default_songs: List[str] = field(default_factory=lambda: list(DEFAULT_SELECTED_SONGS))
    force_eval: bool = False
    force_extract: bool = False
    force_report: bool = False
    models: List[ModelConfig] = field(default_factory=list)
    summaries: List[ExtraSummaryConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineConfig":
        config = cls()
        if "estimated_root" in data:
            config.estimated_root = Path(data["estimated_root"])
        if "ground_truth_root" in data:
            config.ground_truth_root = Path(data["ground_truth_root"])
        if "results_dir" in data:
            config.results_dir = Path(data["results_dir"])
        if "examples_root" in data:
            config.examples_root = Path(data["examples_root"])
        if "report_prefix" in data:
            config.report_prefix = str(data["report_prefix"])
        if "chunk_size" in data:
            config.chunk_size = int(data["chunk_size"])
        if "max_workers" in data:
            config.max_workers = int(data["max_workers"])
        if "peak_dbfs" in data:
            config.peak_dbfs = float(data["peak_dbfs"])
        if "default_songs" in data:
            songs = _string_list(data["default_songs"])
            if songs is not None:
                config.default_songs = songs
        if "force_eval" in data:
            config.force_eval = _boolean(data["force_eval"])
        if "force_extract" in data:
            config.force_extract = _boolean(data["force_extract"])
        if "force_report" in data:
            config.force_report = _boolean(data["force_report"])

        raw_models = data.get("models")
        if not raw_models:
            raise ValueError("Configuration must include at least one model entry under 'models'.")
        config.models = [ModelConfig.from_dict(entry) for entry in raw_models]

        raw_summaries = data.get("summaries") or []
        config.summaries = [ExtraSummaryConfig.from_dict(entry) for entry in raw_summaries]
        return config


def load_pipeline_config(config_path: Path) -> PipelineConfig:
    with open(config_path, "r", encoding="utf-8") as handle:
        print(f"Reading configuration from {config_path}...")
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a JSON object.")
    return PipelineConfig.from_dict(data)


def _should_skip_report(
    *,
    summaries: List[ReportSummaryConfig],
    results_dir: Path,
    report_prefix: str,
    force_report: bool,
) -> bool:
    if force_report:
        return False

    tex_path = results_dir / f"{report_prefix}.tex"
    png_path = results_dir / f"{report_prefix}.png"
    if not tex_path.exists() or not png_path.exists():
        return False

    report_mtime = min(tex_path.stat().st_mtime, png_path.stat().st_mtime)
    for summary in summaries:
        csv_path = Path(summary.csv_path)
        if not csv_path.exists() or csv_path.stat().st_mtime > report_mtime:
            return False
    return True

def run_inference(config_path: str, ckpt_path: str):
    print(f"Running inference for config: {config_path}, ckpt: {ckpt_path}")
    if ckpt_path.endswith("banquet-ev-pre-fz-bal"):
        print("Using local checkpoint for ev-pre-fz-bal")
        subprocess.run(["python", "banquet/train.py", "query_inference", "--ckpt_path", "banquet/ckpt/ev-pre-fz-bal.ckpt", "--config_path", config_path], check=True)
    else:
        print("Using wandb artifact for checkpoint")
        subprocess.run(["python", "banquet/train.py", "query_inference", "--config_path", config_path, "--wandb_artifact", ckpt_path], check=True)


def run_pipeline(config: PipelineConfig) -> None:
    try:
        results_dir = config.results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
        examples_root = config.examples_root
        examples_root.mkdir(parents=True, exist_ok=True)

        combined_summaries: List[ReportSummaryConfig] = []
        for summary in config.summaries:
            combined_summaries.append(
                ReportSummaryConfig(
                    csv_path=summary.csv,
                    label=summary.label,
                    description=summary.description,
                    include_original=summary.include_original,
                )
            )

        for model in config.models:
            label = model.label or model.model_id
            print(f"Running evaluation for {model.model_id} ({model.version}) -> {label}")

            model_audio_path = os.path.join(Path(config.estimated_root) / model.model_id.replace("_", ":") / "lightning_logs" / model.version / "audio")
            config_path = model.config_test_path or config.config_test_path or DEFAULT_CONFIG_PATH
            expected_count = DEFAULT_CONFIG_PATHS.get(Path(config_path), 2)
            if not os.path.exists(model_audio_path) or len(os.listdir(model_audio_path)) != expected_count:
                print(f"No inference results found for model {model.model_id} version {model.version} on {config_path}. Running inference...")
                sys.stdout.flush()
                run_inference(
                    config_path=str(config_path),
                    ckpt_path="gebit-org/wandb-registry-model/" + model.model_id.replace("_", ":")
                )
            else:
                print(f"Inference results found for model {model.model_id} version {model.version}. Skipping inference.")

            evaluate_model(
                model_id=model.model_id,
                version=model.version,
                estimated_root=config.estimated_root,
                ground_truth_root=config.ground_truth_root,
                results_dir=results_dir,
                chunk_size=config.chunk_size,
                skip_existing=not config.force_eval,
                max_workers=config.max_workers,
            )

            if model.extract_examples:
                song_selection = model.songs if model.songs is not None else config.default_songs
                peak_dbfs = model.peak_dbfs if model.peak_dbfs is not None else config.peak_dbfs
                extract_examples_for_model(
                    model_id=model.model_id,
                    version=model.version,
                    estimated_root=config.estimated_root,
                    ground_truth_root=config.ground_truth_root,
                    output_root=examples_root,
                    selected_songs=song_selection,
                    peak_dbfs=peak_dbfs,
                    skip_existing=not config.force_extract,
                )

            summary_csv = results_dir / f"evaluation_summary_{sanitize_model_name(model.model_id)}.csv"
            combined_summaries.append(
                ReportSummaryConfig(
                    csv_path=summary_csv,
                    label=label,
                    description=model.description,
                    include_original=model.include_original,
                )
            )

        skip_report = _should_skip_report(
            summaries=combined_summaries,
            results_dir=results_dir,
            report_prefix=config.report_prefix,
            force_report=config.force_report,
        )

        generate_reports(
            configs=combined_summaries,
            results_dir=results_dir,
            output_prefix=config.report_prefix,
            skip_existing=skip_report,
        )
    except Exception:
        traceback.print_exc()


def main(argv: List[str]) -> None:
    config_path = DEFAULT_PIPELINE_CONFIG_PATH if len(argv) <= 1 else Path(argv[1])
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {config_path}. Provide the path as the first argument."
        )
    print(f"Loading pipeline configuration from {config_path}...")
    pipeline_config = load_pipeline_config(config_path)
    run_pipeline(pipeline_config)


if __name__ == "__main__":
    main(sys.argv)
