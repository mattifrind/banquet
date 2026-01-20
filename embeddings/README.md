# Embedding Training

This folder contains the code for evaluating different embedding models on the SynthSOD dataset. Additionally, it includes training code for fine-tuning the PaSST embedding model on the SynthSOD data. You will need the dataset prepared to run the training and evaluation.

## Contents

- [EmbeddingDataset.py](EmbeddingDataset.py)
	- `EmbeddingDataset`: a lazy-loading, memmapped dataset built from per-instrument `.npy` files.
	- `create_datasets(...)`: creates train/val/test datasets and ensures the instrument list matches across splits.
- [models.py](models.py)
	- `Passt`
	- `TorchVGGish`: VGGish embeddings (via `torchvggish`).
	- `Clap`: CLAP audio embeddings (via HuggingFace `transformers`).
	- `SynthPasst`: PaSST backbone loader for a fine-tuned Lightning checkpoint (local path or W&B artifact).
- [train.py](train.py)
	- `SynthPastEmbeddings`: Lightning module that fine-tunes a PaSST backbone for **instrument classification** (linear head on top of embeddings).
	- CLI entry point for training runs (loggers, checkpoints, early stopping, etc.).
- [evaluation.py](evaluation.py)
	- `compute_embeddings(...)`: batch embedding extraction for a given model and `.npy/.npz` file.
	- Projection + plotting helpers (PCA/t-SNE) and separation metrics (silhouette, Davies–Bouldin, Calinski–Harabasz, etc.).
- [embedding-comparison.py](embedding-comparison.py)
	- Script version of `EmbeddingComparison.ipynb`: runs multiple embedding backbones, caches computed embeddings, prints metrics, and saves plots under `embeddings/images/`.
    - Alternatively, use the notebook for interactive exploration.
- `VisualizeBeethovenEmbeddings.ipynb`: projects/visualizes a set of reference embeddings against SynthSOD centroids.
- `ExampleAudios.ipynb`: quick inspection and sanity checks for audio examples.

## Train

To train the PaSST embedding model on the SynthSOD dataset, use the following command:

```bash
python embeddings/train.py --data_root "../synth-orch-data/data/MSynthSOD-embeddings" --out_dir embeddings/out --batch_size 8 --max_epochs 60 --devices 1 --accelerator gpu --num_workers 6 --weighted_sampling true
```

## Evaluation

To evluate use the `EmbeddingComparison.ipynb` notebook or the `embedding-comparison.py` script.