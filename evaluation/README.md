# Evaluation

This folder contains scripts for evaluating separation quality on the **SynthSOD** dataset (from `synth-orch-data`). The main entrypoint is `evaluation-cli.py`, which runs an end-to-end pipeline:

- run inference - if estimated stems are missing
- compute objective metrics (SNR, SDR, SI-SDR) - if they don't already exist
- optionally extract MP3 examples for qualitative listening
- render combined comparison tables (PNG/LaTeX/CSV) and charts

## Quick start

Run the full pipeline with one JSON config:

`python evaluation/evaluation-cli.py evaluation/config.json`

There is also a Beethoven-specific config: `evaluation/config-beethoven.json`.

Note that the inference step requires the trained model checkpoints (via WandB) and the SynthSOD dataset to be available locally.

## Outputs

- `results/`: metrics and visualizations for every model
- `extracted_examples/`: MP3 examples for qualitative listening
- `beethoven_results/`: separate folder for Beethoven-specific results
- `beethoven-examples/`: MP3 examples for Beethoven pieces