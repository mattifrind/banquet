"""Training / evaluation entrypoints for the Banquet end-to-end system.

This module is primarily used as a CLI via `python banquet/train.py <command>`.
"""

import os
if "CONFIG_ROOT" not in os.environ:
    os.environ["CONFIG_ROOT"] = "./banquet/config"
if "DATA_ROOT" not in os.environ:
    os.environ["DATA_ROOT"] = "/home/alan1/synth-orch-data/data"
if "LOG_ROOT" not in os.environ:
    os.environ["LOG_ROOT"] = "logs/"
if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
import os.path
from pprint import pprint
import random
import string
from types import SimpleNamespace
from typing import List
import pandas as pd
import shutil
import wandb

import glob
import torch
from tqdm import tqdm

from core.data.moisesdb.datamodule import (
    MoisesTestDataModule,
    MoisesValidationDataModule,
    MoisesDataModule,
    MoisesBalancedTrainDataModule,
    MoisesSelectionDataModule
)
from core.losses.base import BaseLossHandler
from core.losses.l1snr import (
    L1SNRDecibelMatchLoss,
    L1SNRLoss,
    WeightedL1Loss,
    L1SNRLossIgnoreSilence,
    LevelMatchingRegularizationLoss
)
from core.metrics.base import BaseMetricHandler, MultiModeMetricHandler
from core.metrics.snr import (
    SafeScaleInvariantSignalNoiseRatio,
    SafeSignalNoiseRatio,
    SafeSignalDistortionRatio,
    PredictedDecibels,
    TargetDecibels,
)
from core.models.ebase import EndToEndLightningSystem

from core.models.e2e.bandit.bandit import Bandit, PasstFiLMConditionedBandit

from omegaconf import OmegaConf
from core.types import OptimizationBundle

from torch import nn, optim
from torch.optim import lr_scheduler

import torchaudio as ta
import numpy as np

import torchmetrics as tm

import pytorch_lightning as pl
import pytorch_lightning.callbacks
import pytorch_lightning.loggers
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.profilers import AdvancedProfiler
from pytorch_lightning.callbacks import DeviceStatsMonitor
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.tuner import Tuner

import torch.backends.cudnn
from TimingCallback import TimingCallback
from typing import Optional

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

def _allowed_classes_to_dict(allowed_classes):
    return {cls.__name__: cls for cls in allowed_classes}


ALLOWED_MODELS = [
    Bandit,
    PasstFiLMConditionedBandit,
]

ALLOWED_MODELS_DICT = _allowed_classes_to_dict(ALLOWED_MODELS)

ALLOWED_DATAMODULES = [
    MoisesDataModule,
    MoisesBalancedTrainDataModule,
    MoisesValidationDataModule,
    MoisesTestDataModule,
    MoisesSelectionDataModule
]

ALLOWED_DATAMODULE_DICT = _allowed_classes_to_dict(ALLOWED_DATAMODULES)

ALLOWED_LOSSES = [
    L1SNRLoss,
    WeightedL1Loss,
    L1SNRDecibelMatchLoss,
    L1SNRLossIgnoreSilence,
    LevelMatchingRegularizationLoss
]

ALLOWED_LOSS_DICT = _allowed_classes_to_dict(ALLOWED_LOSSES)


def _build_model(config: OmegaConf) -> nn.Module:
    """Instantiate the configured model.

    The model class must be whitelisted in `ALLOWED_MODELS`.

    Args:
        config: Loaded experiment config.

    Returns:
        torch.nn.Module: Instantiated model.

    Raises:
        ValueError: If `config.model.cls` is not allowed.
    """

    model_config = config.model

    model_name = model_config.cls
    kwargs = model_config.get("kwargs", {})

    if model_name in ALLOWED_MODELS_DICT:
        model = ALLOWED_MODELS_DICT[model_name](**kwargs)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return model


def _build_inner_loss(config: OmegaConf) -> nn.Module:
    """Instantiate the configured loss module.

    Supports either losses from `ALLOWED_LOSSES` or built-in torch losses.

    Args:
        config: Loaded experiment config.

    Returns:
        torch.nn.Module: Instantiated loss module.

    Raises:
        ValueError: If `config.loss.cls` is unknown.
    """
    loss_config = config.loss

    loss_name = loss_config.cls
    kwargs = loss_config.get("kwargs", {})

    if loss_name in ALLOWED_LOSS_DICT:
        loss = ALLOWED_LOSS_DICT[loss_name](**kwargs)
    elif loss_name in nn.modules.loss.__dict__:
        loss = nn.modules.loss.__dict__[loss_name](**kwargs)
    else:
        raise ValueError(f"Unknown loss name: {loss_name}")

    return loss


def _build_loss(config: OmegaConf) -> BaseLossHandler:
    """Wrap the configured inner loss into a `BaseLossHandler`.

    Args:
        config: Loaded experiment config.

    Returns:
        BaseLossHandler: Handler that knows modality/name and the loss module.
    """
    loss_handler = BaseLossHandler(
        loss=_build_inner_loss(config),
        modality=config.loss.modality,
        name=config.loss.get("name", None),
    )

    return loss_handler


def _standard_metrics(config: OmegaConf) -> MultiModeMetricHandler:
    """Create default metric collections for train/val/test.

    Metrics are created per-stem (i.e., one metric collection per target stem).

    Args:
        config: Loaded experiment config (uses `config.stems`).

    Returns:
        MultiModeMetricHandler: Metrics for train/val/test.
    """
    metrics = MultiModeMetricHandler(
        train_metrics={
            stem: BaseMetricHandler(
                stem=stem,
                metric=tm.MetricCollection(
                    SafeSignalNoiseRatio(),
                    SafeScaleInvariantSignalNoiseRatio(),
                    PredictedDecibels(),
                    TargetDecibels(),
                    SafeSignalDistortionRatio()
                ),
                modality="audio",
                name="snr",
            )
            for stem in config.stems
        },
        val_metrics={
            stem: BaseMetricHandler(
                stem=stem,
                metric=tm.MetricCollection(
                    SafeSignalNoiseRatio(),
                    SafeScaleInvariantSignalNoiseRatio(),
                    PredictedDecibels(),
                    TargetDecibels(),
                    SafeSignalDistortionRatio()
                ),
                modality="audio",
                name="snr",
            )
            for stem in config.stems
        },
        test_metrics={
            stem: BaseMetricHandler(
                stem=stem,
                metric=tm.MetricCollection(
                    SafeSignalNoiseRatio(),
                    SafeScaleInvariantSignalNoiseRatio(),
                    PredictedDecibels(),
                    TargetDecibels(),
                    SafeSignalDistortionRatio()
                ),
                modality="audio",
                name="snr",
            )
            for stem in config.stems
        },
    )

    return metrics


def _build_optimization_bundle(config: OmegaConf) -> OptimizationBundle:
    """Build optimizer/scheduler/warmup configuration for the Lightning system
    based on the experiment config.

    The returned object is a `SimpleNamespace` with fields compatible with the
    expected `OptimizationBundle` structure used by `EndToEndLightningSystem`.

    Args:
        config: Loaded experiment config.

    Returns:
        OptimizationBundle: Optimizer bundle including optional scheduler/warmup.

    Raises:
        ValueError: If an unknown scheduler is configured or warmup is invalid.
    """
    optim_config = config.optim

    print(optim_config)

    optimizer_name = optim_config.optimizer.cls
    kwargs = optim_config.optimizer.get("kwargs", {})

    optimizer = getattr(optim, optimizer_name)

    optim_bundle = SimpleNamespace(
        optimizer=SimpleNamespace(cls=optimizer, kwargs=kwargs), scheduler=None, warmup=None
    )

    scheduler_config = optim_config.get("scheduler", None)

    if scheduler_config is not None:
        scheduler_name = scheduler_config.cls
        scheduler_kwargs = scheduler_config.get("kwargs", {})

        if scheduler_name in lr_scheduler.__dict__:
            scheduler = lr_scheduler.__dict__[scheduler_name]
        else:
            raise ValueError(f"Unknown scheduler name: {scheduler_name}")

        optim_bundle.scheduler = SimpleNamespace(
            cls=scheduler, kwargs=scheduler_kwargs)
        
    warmup_cfg = optim_config.get("warmup", None)
    if warmup_cfg is not None:
        epochs = int(warmup_cfg.get("epochs", 0))
        start_factor = float(warmup_cfg.get("start_factor", 0.01))
        enabled = warmup_cfg.get("enabled", None)
        enabled = bool(enabled) if enabled is not None else (epochs > 0)
        if epochs < 0:
            raise ValueError("warmup.epochs must be >= 0")
        if not (0.0 < start_factor <= 1.0):
            raise ValueError("warmup.start_factor must be in (0, 1]")
        optim_bundle.warmup = SimpleNamespace(
            epochs=epochs,
            start_factor=start_factor,
            enabled=enabled
        )

    return optim_bundle


def _dummy_augmentation():
    return nn.Identity()


def _load_config(config_path: str) -> OmegaConf:
    """Load a YAML config and resolve any top-level `*.yml` includes.

    Args:
        config_path: Path to the root YAML config.

    Returns:
        OmegaConf: Merged configuration.
    """
    config = OmegaConf.load(config_path)

    config_dict = {}

    for k, v in config.items():
        if isinstance(v, str) and v.endswith(".yml"):
            config_dict[k] = OmegaConf.load(v)
        else:
            config_dict[k] = v

    config = OmegaConf.merge(config_dict)

    return config


def _build_datamodule(config: OmegaConf) -> pl.LightningDataModule:
    """Instantiate the configured LightningDataModule.

    The datamodule class must be whitelisted in `ALLOWED_DATAMODULES`.

    Args:
        config: Loaded experiment config.

    Returns:
        pl.LightningDataModule: Instantiated datamodule.
    """

    DataModule = ALLOWED_DATAMODULE_DICT[config.data.cls]

    datamodule = DataModule(
        data_root=config.data.data_root,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        train_kwargs=config.data.get("train_kwargs", None),
        val_kwargs=config.data.get("val_kwargs", None),
        test_kwargs=config.data.get("test_kwargs", None),
        datamodule_kwargs=config.data.get("datamodule_kwargs", None),
    )

    return datamodule


def train(
    config_path: str,
    profile: bool = False,
    ckpt_path: str = None,
    validate_only: bool = False,
    inference_only: bool = False,
    output_dir: str = None,
    test_datamodule: bool = False,
    precision="32",
    learning_rate_finder: bool = False,
    project="banquet-orch",
    wandb_disabled: bool = False,
    wandb_artifact: Optional[str] = None,
    max_time="02:00:00:00"
):
    """Train using the configured experiment.

    Args:
        config_path: Path to the experiment YAML.
        profile: If True, runs a short profiling session.
        ckpt_path: Optional checkpoint path to resume from or use for inference.
        validate_only: If True, only runs validation.
        inference_only: If True, runs prediction/inference.
        output_dir: Output directory for inference artifacts.
        test_datamodule: If True, iterates over train/val/test loaders and exits.
        precision: Lightning precision setting (e.g. "32", "16-mixed").
        learning_rate_finder: If True, runs Lightning tuner LR finder.
        project: W&B project name.
        wandb_disabled: If True, disables W&B logging.
        wandb_artifact: Optional W&B artifact spec to download a checkpoint from.
        max_time: Trainer `max_time` (e.g. "02:00:00:00").
    """
    wandb.init(project=project, mode="disabled" if wandb_disabled else "online")
    config = _load_config(config_path)

    pl.seed_everything(config.seed, workers=True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    if inference_only:
        config["data"]["batch_size"] = 1

    datamodule = _build_datamodule(config)
    
    if wandb_artifact is not None:
        ckpt_path = _download_ckpt_from_wandb(
            artifact_spec=wandb_artifact
        )

    if test_datamodule:
        for batch in tqdm(datamodule.train_dataloader()):
            pass

        for batch in tqdm(datamodule.val_dataloader()):
            pass

        for batch in tqdm(datamodule.test_dataloader()):
            pass

        return

    model = _build_model(config)
    loss_handler = _build_loss(config)

    system = EndToEndLightningSystem(
        model=model,
        loss_handler=loss_handler,
        metrics=_standard_metrics(config),
        augmentation_handler=_dummy_augmentation(),
        inference_handler=config.get("inference", None),
        optimization_bundle=_build_optimization_bundle(config),
        fast_run=config.fast_run,
        batch_size=config.data.batch_size,
        effective_batch_size=config.data.get("effective_batch_size", None),
        commitment_weight=config.get("commitment_weight", 1.0),
    )

    logger = WandbLogger(project, log_model="True")
    logger.watch(model, log_freq=500)
    torch.set_num_threads(1)

    callbacks = [
        pytorch_lightning.callbacks.ModelCheckpoint(
            monitor=config.trainer.callbacks.checkpoint.monitor,
            mode=config.trainer.callbacks.checkpoint.mode,
            save_top_k=config.trainer.callbacks.checkpoint.save_top_k,
            save_last=config.trainer.callbacks.checkpoint.save_last,
        ),
        pytorch_lightning.callbacks.RichModelSummary(max_depth=3),
        #EarlyStopping(monitor="val/loss/target/audio", mode="min", patience=5),
        DeviceStatsMonitor(),
        TimingCallback(),
        LearningRateMonitor(logging_interval='step', log_weight_decay=True, log_momentum=True),
    ]

    if profile:
        profiler = AdvancedProfiler(filename="profile.txt", dirpath=".")

    if config.trainer.accumulate_grad_batches is None:
        config.trainer.accumulate_grad_batches = 1
        if config.data.effective_batch_size is not None:
            config.trainer.accumulate_grad_batches = int(
                config.data.effective_batch_size / config.data.batch_size
            )
            print(f"Setting accumulate_grad_batches to {config.trainer.accumulate_grad_batches}")

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        max_epochs=1 if profile else config.trainer.max_epochs,
        callbacks=callbacks,
        logger=logger,
        profiler=profiler if profile else None,
        limit_train_batches=int(8) if profile else float(1.0),
        limit_val_batches=int(8) if profile else float(0.2),
        accumulate_grad_batches=config.trainer.accumulate_grad_batches,
        precision=precision,
        gradient_clip_val=config.trainer.get("gradient_clip_val", None),
        gradient_clip_algorithm=config.trainer.get(
            "gradient_clip_algorithm", "norm"),
        deterministic=True,
        max_time=max_time
    )

    if validate_only:
        trainer.validate(system, datamodule, ckpt_path=ckpt_path)
    elif inference_only:
        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(ckpt_path)), "inference"
            )
            system.set_output_path(output_dir)
        trainer.predict(system, datamodule, ckpt_path=ckpt_path)
    else:
        if learning_rate_finder:
            print("Learning rate finder...")
            tuner = Tuner(trainer)
            lr_finder = tuner.lr_find(
                model=system,
                datamodule=datamodule,
                attr_name="learning_rate",
                min_lr=1e-6,
                max_lr=1e-1,
            )
            system.learning_rate = float(lr_finder.suggestion())
            fig = lr_finder.plot(suggest=True)
            logger.experiment.log({"lr_finder": wandb.Image(fig)})
            print(f"Setting learning rate to {system.learning_rate}")
        trainer.logger.log_hyperparams(OmegaConf.to_object(config))
        trainer.logger.save()
        trainer.fit(system, datamodule, ckpt_path=ckpt_path)
    wandb.finish()

def query_inference(config_path: str, ckpt_path: Optional[str] = None, wandb_artifact: Optional[str] = None):
    """
    Run inference on the test set, saving outputs to CSVLogger folder.
    If wandb_artifact is provided, it should be a W&B artifact string like
    "username/projectname/artifactname:version" pointing to a model checkpoint.
    The checkpoint will be downloaded from W&B and used for inference.
    """
    config = _load_config(config_path)

    if (ckpt_path is None) and (wandb_artifact is None):
            raise ValueError("Provide either `ckpt_path` or `wandb_artifact`.")
        
    wandb.init(project="banquet-orch-test")

    pprint(config)
    pprint(config.data.inference_kwargs)

    if wandb_artifact is not None:
        ckpt_path = _download_ckpt_from_wandb(
            artifact_spec=wandb_artifact
        )

    datamodule = _build_datamodule(config)

    model = _build_model(config)
    loss_handler = _build_loss(config)

    system = EndToEndLightningSystem(
        model=model,
        loss_handler=loss_handler,
        metrics=_standard_metrics(config),
        augmentation_handler=_dummy_augmentation(),
        inference_handler=config.data.inference_kwargs,
        optimization_bundle=_build_optimization_bundle(config),
        fast_run=config.fast_run,
        batch_size=config.data.batch_size,
        effective_batch_size=config.data.get("effective_batch_size", None),
        commitment_weight=config.get("commitment_weight", 1.0),
    )

    rand_str = "".join(
        random.choice(string.ascii_uppercase + string.digits) for _ in range(6)
    )
    identifier = os.environ.get("SLURM_JOB_ID", rand_str)
    if wandb_artifact is not None:
        identifier = wandb_artifact

    use_own_query = config.data.test_kwargs.get("use_own_query", False)

    prefix = "inference-o" if use_own_query else "inference-d"

    logger = pytorch_lightning.loggers.CSVLogger(
        save_dir=os.path.join(
            config.trainer.logger.save_dir,
            prefix,
            identifier,
        ),
    )

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        logger=logger,
    )

    os.makedirs(trainer.logger.log_dir, exist_ok=True)

    with open(trainer.logger.log_dir + "/config.txt", "w") as f:
        f.write(ckpt_path)

    trainer.logger.log_hyperparams(OmegaConf.to_object(config))
    trainer.logger.save()

    dl = datamodule.test_dataloader()

    trainer.predict(system, dl, ckpt_path=ckpt_path, return_predictions=False)

def _find_ckpt_file(folder: str) -> str:
    """
    Pick a checkpoint file from a folder. Prefers:
        - files containing 'best' in name,
        - then '*.ckpt' with highest epoch-ish pattern,
        - else the first '*.ckpt'.
    """
    candidates = glob.glob(os.path.join(folder, "**", "*.ckpt"), recursive=True)
    if not candidates:
        candidates = glob.glob(os.path.join(folder, "**", "*.pth"), recursive=True)

    if not candidates:
        raise FileNotFoundError(f"No checkpoint (*.ckpt|*.pth) found under: {folder}")

    bests = [p for p in candidates if "best" in os.path.basename(p).lower()]
    if bests:
        return bests[0]
    candidates.sort()
    return candidates[-1]

def _download_ckpt_from_wandb(artifact_spec: str) -> str:
    """
    Download a W&B artifact and return a path to a checkpoint file within it.
    """
    run = wandb.run
    print(f"[SynthPasst] Downloading checkpoint from W&B artifact: {artifact_spec}")
    if run is None:
        api = wandb.Api()
        artifact = api.artifact(artifact_spec, type="model")
    else:
        print(f"[SynthPasst] Using run id: {run.id}")
        artifact = run.use_artifact(artifact_spec, type="model")
    artifact_dir = artifact.download()
    ckpt_path = _find_ckpt_file(artifact_dir)
    return ckpt_path


def inference_byoq(
    ckpt_path: str,
    input_path: str,
    query_path: str,
    output_path: str,
    config_path: str = None,
    stem_name: str = "target",
    model_fs: int = 44100,
    query_length_seconds: float = 10.0,
    batch_size: int = None,
    use_cuda: bool = True
):
    """Inference with a user-provided query audio file (BYOQ).

    This loads both mixture and query audio from disk, resamples to the model
    sample rate (44.1kHz), tiles/truncates the query to 10s, and writes a single
    estimated target wav.

    Args:
        ckpt_path: Model checkpoint to load.
        input_path: Path to mixture audio file.
        query_path: Path to query audio file.
        output_path: Path to write the estimated target wav.
        config_path: Optional config path (defaults to a bandit test config).
        stem_name: Name used to label the estimated output.
        model_fs: Model sample rate (must be 44100).
        query_length_seconds: Query length (currently must be 10.0).
        batch_size: Optional inference batch size override.
        use_cuda: If True, move model to CUDA if available.
    """

    assert query_length_seconds == 10.0, "Only 10s queries are supported at the moment."
    assert model_fs == 44100, "Only 44.1kHz models are supported at the moment."

    if config_path is None:
        config_path = "./expt/bandit-everything-test.yml"

    config = _load_config(config_path)

    if batch_size is not None:
        config.data.inference_kwargs.batch_size = batch_size

    pprint(config)
    pprint(config.data.inference_kwargs)

    model = _build_model(config)
    loss_handler = _build_loss(config)

    system = EndToEndLightningSystem.load_from_checkpoint(
        os.path.expandvars(ckpt_path),
        strict=True,
        model=model,
        loss_handler=loss_handler,
        metrics=_standard_metrics(config),
        augmentation_handler=_dummy_augmentation(),
        inference_handler=config.data.inference_kwargs,
        optimization_bundle=_build_optimization_bundle(config),
        fast_run=config.fast_run,
        batch_size=config.data.batch_size,
        effective_batch_size=config.data.get("effective_batch_size", None),
        commitment_weight=config.get("commitment_weight", 1.0),
    )

    if use_cuda:
        system.cuda()
    else:
        system.cpu()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    mixture, fsm = ta.load(input_path)
    query, fsq = ta.load(query_path)

    if fsm != model_fs:
        mixture = ta.functional.resample(
            mixture, orig_freq=fsm, new_freq=model_fs)

    if fsq != model_fs:
        query = ta.functional.resample(query, orig_freq=fsq, new_freq=model_fs)

    if query.shape[1] > int(query_length_seconds * model_fs):
        print(
            f"Query is longer than {query_length_seconds} seconds. Truncating.")
        query = query[:, :int(query_length_seconds * model_fs)]
    elif query.shape[1] < int(query_length_seconds * model_fs):
        print(f"Query is shorter than {query_length_seconds} seconds. Tiling.")
        query = torch.cat(
            [query] * (int(query_length_seconds * model_fs) // query.shape[1] + 1), dim=1)
        query = query[:, :int(query_length_seconds * model_fs)]

    query = query.unsqueeze(0).to(device=system.device)
    mixture = mixture.unsqueeze(0).to(device=system.device)

    batch = {
        "mixture": {"audio": mixture},
        "query": {
            "audio": query
        },
        "metadata": {"stem": [stem_name]},
        "estimates": {},
    }

    print("mixture", mixture.shape)
    print("query", query.shape)
    out = system.chunked_inference(batch)

    estimate = out["estimates"][stem_name]["audio"].squeeze().cpu()

    if fsm != model_fs:
        print("Resampling estimate back to the mixture's original sampling rate.")
        estimate = ta.functional.resample(
            estimate, orig_freq=model_fs, new_freq=fsm)

    ta.save(output_path, estimate, fsm)


if __name__ == "__main__":
    import fire

    fire.Fire()
