
# Master Thesis

This repository contains the code for training and evaluating the BANQUET model for orchestral source separation. The model is trained and evaluated on the SynthSOD dataset. To get started, follow the instructions below.

## Structure

- `banquet/`: main BANQUET training/inference code (modified from the original repo). See `banquet/README.md`.
	- Experiment bundles: `banquet/expt/` (`banquet/expt/README.md`)
	- Component configs: `banquet/config/` (`banquet/config/README.md`)
- `embeddings/`: embedding backbones evaluation + PaSST embedding fine-tuning. See `embeddings/README.md`.
- `evaluation/`: evaluation pipeline/scripts and result exporting. See `evaluation/README.md`.
- `jobs/`: SLURM job scripts for training/eval on HPC. See `jobs/README.md`.
- `logs/`, `lightning_logs/`, `wandb/`: local run logs and offline/online experiment traces.

## Requirements
```bash
pip install ipywidgets pandas torch numpy torchaudio pytorch-lightning torchmetrics tqdm soundfile librosa matplotlib omegaconf fire torch-audiomentations hear21passt wandb lightning rich pydub
pip install -U 'tensorboard'
# OR
pip install -r requirements.txt
```

Additional for embeddings folder
```bash
pip install torchvggish transformers
```

The train scripts will ask for wandb login on first run. Create an account at https://wandb.ai/ if you don't have one. All logs and model checkpoints will be saved to wandb.

## Data Preparation

Clone the dataset repository and place the data folder on the same device. You will need to change the `DATA_ROOT` path accordingly.

## Training

You can set different paths for the data, config, and logs in the bash commands below. Otherwise, the defaults will be used.

```bash
export CONFIG_ROOT="./banquet/config"
export DATA_ROOT="/home/alan1/synth-orch-data/data"
export LOG_ROOT="logs/"
```

Training commands (replace with your desired config):

```bash
# Pretraining
python banquet/train.py train --config_path="banquet/expt/synth-sod/pretraining/selection-pretraining.yml" --output_dir="models" --project banquet-orch-pre

# Standard training
python banquet/train.py train --config_path="banquet/expt/synth-sod/ex2_batch_size_regularized/orchestra-bal-pretrained-32-batch.yml" --output_dir="models"
```

## Evaluation

Full testing pipeline can be run with the following command:

```bash
python evaluation/evaluation-cli.py
```

Manual testing commands:

```bash
python banquet/train.py query_inference --config_path="banquet/expt/synth-sod/test/orchestra-test.yml" --wandb_artifact="gebit-org/wandb-registry-model/synth-orchestra:v4"
python banquet/train.py query_inference --config_path="banquet/expt/synth-sod/test/strings-orchestra-test.yml" --wandb_artifact="gebit-org/wandb-registry-model/synth-strings:v1"
python banquet/train.py query_inference --config_path="banquet/expt/synth-sod/test/orchestra-test-standard-passt.yml" --ckpt_path="banquet/ckpt/ev-pre-aug.ckpt"
```

The rest of the evaluation can be found in the `evaluation` folder.
(Batch size needs to be set to 1 for testing)

## Additional information

Use `nohup` and `&` to run the training and evaluation in the background.