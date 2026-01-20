# Banquet Core

This folder contains the reusable building blocks used by Banquet training and evaluation:

- PyTorch Lightning model wrapper(s) for end-to-end source separation.
- Dataset + DataModule utilities.
- Common losses and metrics.
- Shared type definitions used across the codebase.

## Layout

- `core/data/`: dataset abstractions and MoisesDB datasets/datamodules.
- `core/models/`: Lightning system(s) and model wrappers.
- `core/losses/`: loss implementations.
- `core/metrics/`: metric implementations (SNR/SDR variants, etc.).
- `core/types/`: shared types and handler interfaces.