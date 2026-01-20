# Config Folder

This folder contains configuration files for different components of the Banquet system. The configurations are used from the experiment `yml` files located in `banquet/expt/synth-sod`.

- **data**: Different datasets and splits.
    - **orchestra**: Full orchestra dataset.
    - **pre**: Datasets used for pretraining
    - **strings**: Dataset containing only string instruments.
    - **beethoven**: Beethoven dataset used for testing.
- **losses**: Different loss functions used during training.
- **models**: Model architectures with different pretraining and embedding models.
- **optim**: Optimizer configurations for Adam.
- **trainer**: Training configurations including batch size or max epochs.