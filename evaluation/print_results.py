"""Render evaluation summaries as LaTeX and PNG tables."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INSTRUMENTS = [
    ("Violin", "violin"),
    ("Viola", "viola"),
    ("Cello", "cello"),
    ("Bass", "bass"),
    ("Flute", "flute"),
    ("Clarinet", "clarinet"),
    ("Oboe", "oboe"),
    ("Bassoon", "bassoon"),
    ("Coranglais", "coranglais"),
    ("Piccolo", "piccolo"),
    ("Horn", "horn"),
    ("Trombone", "trombone"),
    ("Trumpet", "trumpet"),
    ("Tuba", "tuba"),
    ("Timpani", "timpani"),
    ("Untuned Percussion", "untunedpercussion"),
    ("Harp", "harp"),
]

ORIGINAL_DESCRIPTION = "Original (unmodified) signal score"


@dataclass
class MetricSpec:
    name: str
    display_name: str
    mean_field: str
    median_field: str
    inst_prefix: str
    orig_mean_field: str
    orig_median_field: str
    orig_inst_prefix: str


@dataclass
class SummaryConfig:
    csv_path: Path
    label: str
    description: str = ""
    include_original: bool = False


def _format_col_bold_max(values: List[float]) -> List[str]:
    finite_values = [v for v in values if np.isfinite(v)]
    if not finite_values:
        return ["" for _ in values]
    max_val = np.nanmax(finite_values)
    formatted = []
    for v in values:
        if np.isfinite(v) and abs(v - max_val) < 1e-12:
            formatted.append(r"\textbf{" + f"{v:.2f}" + "}")
        elif np.isfinite(v):
            formatted.append(f"{v:.2f}")
        else:
            formatted.append("")
    return formatted


def _format_visual_value(value: float) -> str:
    if not np.isfinite(value):
        return "/"
    return f"{value:.2f}"


def _build_visualized_dataframe(
    combined_df: pd.DataFrame,
    instrument_names: List[str],
) -> pd.DataFrame:
    visual_df = combined_df.copy()
    for col in instrument_names + ["Mean", "Median"]:
        visual_df[col] = visual_df[col].astype(float).map(_format_visual_value)
    return visual_df


def _build_latex_dataframe(
    combined_df: pd.DataFrame,
    instrument_names: List[str],
) -> pd.DataFrame:
    latex_df = combined_df.copy()
    for name in instrument_names:
        latex_df[name] = _format_col_bold_max(latex_df[name].tolist())
    latex_df["Mean"] = _format_col_bold_max(latex_df["Mean"].tolist())
    latex_df["Median"] = _format_col_bold_max(latex_df["Median"].tolist())
    return latex_df


def _render_latex_table(latex_df: pd.DataFrame, instrument_names: List[str]) -> str:
    latex_table = latex_df.to_latex(
        index=False,
        column_format="ll" + "c" * (len(instrument_names) + 2),
        escape=False,
    )
    lines = latex_table.splitlines()

    header_idx = None
    for idx, line in enumerate(lines):
        if "Model" in line and "Description" in line and "&" in line:
            header_idx = idx
            break

    preamble = "\\rowcolors{2}{white}{white}\n\\definecolor{HeaderGray}{RGB}{230,230,230}\n"

    if header_idx is not None:
        lines.insert(header_idx, r"\rowcolor{HeaderGray}")

    for idx, line in enumerate(lines):
        if line.strip().startswith(r"\begin{tabular}"):
            lines.insert(idx, preamble)
            break

    return "% Requires: \\usepackage[table]{xcolor}\n" + "\n".join(lines)


def _write_latex_table(
    tex_path: Path,
    combined_df: pd.DataFrame,
    instrument_names: List[str],
) -> None:
    latex_df = _build_latex_dataframe(combined_df, instrument_names)
    latex_colored = _render_latex_table(latex_df, instrument_names)
    with open(tex_path, "w", encoding="utf-8") as handle:
        handle.write(latex_colored)


def _write_visualized_csv(
    csv_path: Path,
    combined_df: pd.DataFrame,
    instrument_names: List[str],
) -> None:
    visual_df = _build_visualized_dataframe(combined_df, instrument_names)
    visual_df.to_csv(csv_path, index=False)


def _write_png_table(
    png_path: Path,
    combined_df: pd.DataFrame,
    instrument_names: List[str],
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis("off")

    col_labels = ["Model", "Description"] + instrument_names + ["Mean", "Median"]
    cell_text = []
    for _, row in combined_df.iterrows():
        entries = [row["Model"], row["Description"]]
        for name in instrument_names + ["Mean", "Median"]:
            entries.append(_format_visual_value(float(row[name])))
        cell_text.append(entries)

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for (row_idx, col_idx), cell in table.get_celld().items():
        if row_idx == 0:
            cell.set_height(0.06)
        else:
            cell.set_height(0.05)
        if col_idx == 0:
            cell.set_width(0.12)
        elif col_idx == 1:
            cell.set_width(0.18)
        else:
            cell.set_width(0.70 / (len(instrument_names) + 2))

    header_color = (0.9, 0.9, 0.9)
    for col_idx in range(len(col_labels)):
        table[(0, col_idx)].set_facecolor(header_color)

    for offset, name in enumerate(instrument_names, start=2):
        values = combined_df[name].tolist()
        finite_vals = [v for v in values if np.isfinite(v)]
        if not finite_vals:
            continue
        max_val = np.nanmax(finite_vals)
        for row_idx, value in enumerate(values, start=1):
            if np.isfinite(value) and abs(value - max_val) < 1e-12:
                table[(row_idx, offset)].get_text().set_fontweight("bold")

    mean_values = combined_df["Mean"].tolist()
    finite_mean = [v for v in mean_values if np.isfinite(v)]
    if finite_mean:
        max_mean = np.nanmax(finite_mean)
        mean_col_idx = 2 + len(instrument_names)
        for row_idx, value in enumerate(mean_values, start=1):
            if np.isfinite(value) and abs(value - max_mean) < 1e-12:
                table[(row_idx, mean_col_idx)].get_text().set_fontweight("bold")

    median_values = combined_df["Median"].tolist()
    finite_median = [v for v in median_values if np.isfinite(v)]
    if finite_median:
        max_median = np.nanmax(finite_median)
        median_col_idx = 2 + len(instrument_names) + 1
        for row_idx, value in enumerate(median_values, start=1):
            if np.isfinite(value) and abs(value - max_median) < 1e-12:
                table[(row_idx, median_col_idx)].get_text().set_fontweight("bold")

    plt.tight_layout()
    plt.title(title)
    plt.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _build_combined_dataframe(
    configs: Iterable[SummaryConfig],
    metric: MetricSpec,
) -> pd.DataFrame:
    rows = []
    instrument_names = [label for label, _ in INSTRUMENTS]
    original_added = False

    for config in configs:
        csv_path = Path(config.csv_path)
        if not csv_path.exists():
            print(f"Warning: file not found - {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            print(f"Warning: file empty - {csv_path}")
            continue

        record = df.iloc[0]
        row = {
            "Model": config.label,
            "Description": config.description,
        }
        for label, key in INSTRUMENTS:
            row[label] = float(record.get(f"{metric.inst_prefix}{key}", np.nan))
        row["Mean"] = float(record.get(metric.mean_field, np.nan))
        row["Median"] = float(record.get(metric.median_field, np.nan))
        rows.append(row)

        if config.include_original and not original_added:
            original_row = {
                "Model": "Original",
                "Description": ORIGINAL_DESCRIPTION,
            }
            for label, key in INSTRUMENTS:
                original_row[label] = float(record.get(f"{metric.orig_inst_prefix}{key}", np.nan))
            original_row["Mean"] = float(record.get(metric.orig_mean_field, np.nan))
            original_row["Median"] = float(record.get(metric.orig_median_field, np.nan))
            rows.append(original_row)
            original_added = True

    if not rows:
        raise ValueError("No evaluation summaries available to render.")

    columns = ["Model", "Description"] + instrument_names + ["Mean", "Median"]
    return pd.DataFrame(rows, columns=columns)


def generate_reports(
    configs: Iterable[SummaryConfig],
    results_dir: Path,
    output_prefix: str,
    *,
    skip_existing: bool = True,
) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        MetricSpec(
            name="si_sdr",
            display_name="SI-SDR in dB",
            mean_field="mean_si_sdr",
            median_field="median_si_sdr",
            inst_prefix="median_si_sdr_",
            orig_mean_field="mean_si_sdr_orig",
            orig_median_field="median_si_sdr_orig",
            orig_inst_prefix="median_si_sdr_orig_",
        ),
        MetricSpec(
            name="snr",
            display_name="SNR in dB",
            mean_field="mean_snr",
            median_field="median_snr",
            inst_prefix="median_snr_",
            orig_mean_field="mean_snr_orig",
            orig_median_field="median_snr_orig",
            orig_inst_prefix="median_snr_orig_",
        ),
    ]

    instrument_names = [label for label, _ in INSTRUMENTS]

    for metric in metrics:
        prefix = f"{output_prefix}_{metric.name}"

        tex_path = results_dir / f"{prefix}.tex"
        png_path = results_dir / f"{prefix}.png"
        csv_path = results_dir / f"{prefix}.csv"

        if skip_existing and tex_path.exists() and png_path.exists() and csv_path.exists():
            print(f"Skipping report generation for {metric.name}; {tex_path} already exists.")
            continue

        combined_df = _build_combined_dataframe(configs, metric)

        _write_latex_table(tex_path, combined_df, instrument_names)
        _write_visualized_csv(csv_path, combined_df, instrument_names)
        _write_png_table(
            png_path,
            combined_df,
            instrument_names,
            title=f"Evaluation Results on SynthSOD ({metric.display_name})",
        )

        print(f"Generated {tex_path}, {png_path}, and {csv_path} for {metric.name}.")


def _parse_entry(arg: str) -> SummaryConfig:
    parts = [segment.strip() for segment in arg.split(",") if segment.strip()]
    data = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(f"Invalid entry segment: '{part}'")
        key, value = part.split("=", 1)
        data[key.strip().lower()] = value.strip()

    if "csv" not in data or "label" not in data:
        raise ValueError("Entry must include csv and label fields.")

    include_original = data.get("original", "false").lower() in {"1", "true", "yes"}
    return SummaryConfig(
        csv_path=Path(data["csv"]),
        label=data["label"],
        description=data.get("description", ""),
        include_original=include_original,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render evaluation summaries into LaTeX and PNG tables.")
    parser.add_argument(
        "--entry",
        action="append",
        default=[],
        help="Model summary specification: label=...,csv=...,description=...,original=true/false",
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-prefix", default="combined_results")
    parser.add_argument("--no-skip", action="store_true", help="Recompute even if outputs exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.entry:
        raise SystemExit("Provide at least one --entry specification.")

    configs = [_parse_entry(entry) for entry in args.entry]
    generate_reports(
        configs=configs,
        results_dir=Path(args.results_dir),
        output_prefix=args.output_prefix,
        skip_existing=not args.no_skip,
    )


if __name__ == "__main__":
    main()


