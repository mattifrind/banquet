import math
import os.path
from collections import defaultdict
from itertools import chain, combinations
from pprint import pprint
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple, Type, TypedDict

import pytorch_lightning as pl
import torch
import torchaudio as ta
import torchmetrics as tm
from torch import nn, optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR
from tqdm import tqdm

from torch.nn import functional as F

from core.types import BatchedInputOutput, OperationMode, RawInputType, SimpleishNamespace
from core.types import (
    InputType,
    OutputType,
    LossOutputType,
    MetricOutputType,
    ModelType,
    OptimizerType,
    SchedulerType,
    MetricType,
    LossType,
    OptimizationBundle,
    LossHandler,
    MetricHandler,
    AugmentationHandler,
    InferenceHandler,
)


import psutil, os, torch
import gc
PROC = psutil.Process(os.getpid())


class EndToEndLightningSystem(pl.LightningModule):
    def __init__(
        self,
        model: ModelType,
        loss_handler: LossHandler,
        metrics: MetricHandler,
        augmentation_handler: AugmentationHandler,
        inference_handler: InferenceHandler,
        optimization_bundle: OptimizationBundle,
        fast_run: bool = False,
        commitment_weight: float = 1.0,
        batch_size: Optional[int] = None,
        effective_batch_size: Optional[int] = None
    ) -> None:
        super().__init__()

        self.model = model

        self.loss = loss_handler

        self.metrics = metrics
        self.optimization = optimization_bundle
        self.augmentation = augmentation_handler
        self.inference = inference_handler

        self.fast_run = fast_run

        self.model.fast_run = fast_run

        self.commitment_weight = commitment_weight

        self.batch_size = batch_size
        self.effective_batch_size = effective_batch_size if effective_batch_size is not None else batch_size
        self.accum_ratio = self.effective_batch_size // self.batch_size if self.effective_batch_size is not None else 1

        self.output_dir = None
        self.split_size = None

        cfg_lr = float(getattr(self.optimization.optimizer, "kwargs", {}).get("lr", 1e-3))
        self.base_learning_rate = cfg_lr
        self.save_hyperparameters({"base_learning_rate": self.base_learning_rate})

    def configure_optimizers(self):
        opt_kwargs = dict(self.optimization.optimizer.kwargs)
        opt_kwargs["lr"] = float(self.base_learning_rate)

        optimizer = self.optimization.optimizer.cls(
            self.model.parameters(),
            **opt_kwargs
        )

        main_sched = None
        main_sched_dict = None
        if self.optimization.scheduler is not None:
            sch_kwargs = dict(self.optimization.scheduler.kwargs)
            main_sched = self.optimization.scheduler.cls(optimizer, **sch_kwargs)
            main_sched_dict = {"scheduler": main_sched}  # default interval='epoch'

        warm_cfg = getattr(self.optimization, "warmup", None)

        def _as_bool(x, default=False):
            return bool(x) if x is not None else default

        if warm_cfg is not None:
            epochs = int(getattr(warm_cfg, "epochs", 0))
            start_factor = float(getattr(warm_cfg, "start_factor", 0.01))
            enabled = _as_bool(getattr(warm_cfg, "enabled", None), epochs > 0)

            if enabled and epochs > 0:
                warmup = LinearLR(
                    optimizer,
                    start_factor=start_factor,
                    end_factor=1.0,
                    total_iters=epochs,
                )

                if main_sched is None:
                    return {
                        "optimizer": optimizer,
                        "lr_scheduler": {
                            "scheduler": warmup,
                            "interval": "epoch",
                        },
                    }
                else:
                    chained = SequentialLR(
                        optimizer,
                        schedulers=[warmup, main_sched],
                        milestones=[epochs]
                    )
                    return {
                        "optimizer": optimizer,
                        "lr_scheduler": {
                            "scheduler": chained,
                            "interval": "epoch",
                        },
                    }
    
        self.learning_rate = self.base_learning_rate
        ret = {"optimizer": optimizer}
        if main_sched_dict is not None:
            ret["lr_scheduler"] = main_sched_dict
        return ret

    def compute_loss(
        self,
        batch: BatchedInputOutput,
        mode=OperationMode.TRAIN
    ) -> LossOutputType:
        loss_dict = self.loss(batch)
        return loss_dict

    # TODO: move to a metric handler
    def update_metrics(
        self,
        batch: BatchedInputOutput,
        mode: OperationMode = OperationMode.TRAIN,
    ) -> None:
        metrics: MetricType = self.metrics.get_mode(mode)
        for stem, metric in metrics.items():
            if stem not in batch.estimates.keys() and stem not in batch.metadata["stem"]:
                continue
            metric.update(batch)

    # TODO: move to a metric handler
    def compute_metrics(self, mode: OperationMode) -> MetricOutputType:
        metrics: MetricType = self.metrics.get_mode(mode)

        metric_dict = {}

        for stem, metric in metrics.items():
            md = metric.compute()
            metric_dict.update({f"{stem}/{k}": v for k, v in md.items()})

        self.log_dict(metric_dict, prog_bar=True, logger=False)

        return metric_dict

    # TODO: move to a metric handler
    def reset_metrics(self, mode: OperationMode) -> None:
        metrics: MetricType = self.metrics.get_mode(mode)

        for _, metric in metrics.items():
            metric.reset()

    def forward(self, batch: RawInputType) -> Tuple[InputType, OutputType]:
        batch = self.model(batch)
        return batch

    def common_step(
        self, batch: RawInputType, mode: OperationMode, batch_idx: int = -1
    ) -> Tuple[OutputType, LossOutputType]:
        batch = BatchedInputOutput.from_dict(batch)
        batch = self.forward(batch)

        loss_dict = self.compute_loss(batch, mode=mode)

        if not self.fast_run:
            with torch.no_grad():
                self.update_metrics(batch, mode=mode)

        return loss_dict

    def training_step(self, batch: RawInputType, batch_idx: int) -> LossOutputType:
        # augmented_batch = self.augmentation(batch, mode=OperationMode.TRAIN)

        self.model.train()

        loss_dict = self.common_step(batch, mode=OperationMode.TRAIN, batch_idx=batch_idx)

        self.log_dict_with_prefix(loss_dict, prefix=OperationMode.TRAIN, prog_bar=True)

        return loss_dict

    def on_train_batch_end(
        self, outputs: OutputType, batch: RawInputType, batch_idx: int
    ) -> None:

        if self.fast_run:
            return

        if (batch_idx + 1) % self.accum_ratio == 0:
            metric_dict = self.compute_metrics(mode=OperationMode.TRAIN)
            self.log_dict_with_prefix(metric_dict, prefix=OperationMode.TRAIN)
            self.reset_metrics(mode=OperationMode.TRAIN)

    @torch.inference_mode()
    def validation_step(
        self, batch: RawInputType, batch_idx: int, dataloader_idx: int = 0
    ) -> Dict[str, Any]:

        self.model.eval()

        with torch.inference_mode():
            loss_dict = self.common_step(batch, mode=OperationMode.VAL)

        self.log_dict_with_prefix(loss_dict, prefix=OperationMode.VAL)

        return loss_dict

    def on_validation_epoch_start(self) -> None:
        self.reset_metrics(mode=OperationMode.VAL)

    def on_validation_epoch_end(self) -> None:
        if self.fast_run:
            return

        metric_dict = self.compute_metrics(mode=OperationMode.VAL)
        self.log_dict_with_prefix(
            metric_dict, OperationMode.VAL, prog_bar=True, add_dataloader_idx=False
        )
        self.reset_metrics(mode=OperationMode.VAL)

    
    def save_to_audio(self, batch: BatchedInputOutput, batch_idx: int) -> None:
        assert batch["mixture"]["audio"].shape[0] == 1
        song_id = batch.metadata["mix"][0]
        stem = batch.metadata["stem"][0]

        log_dir = os.path.join(self.logger.log_dir, "audio", song_id)
        os.makedirs(log_dir, exist_ok=True)

        audio = batch.estimates[stem]["audio"].squeeze(0).detach().cpu()
        audio_path = os.path.join(log_dir, f"{stem}.flac")
        ta.save(audio_path, audio, self.inference.fs)

    def save_vdbo_to_audio(self, batch: BatchedInputOutput, batch_idx: int) -> None:
        assert batch["mixture"]["audio"].shape[0] == 1
        song_id = batch.metadata["song_id"][0]

        log_dir = os.path.join(self.logger.log_dir, "audio", song_id)
        os.makedirs(log_dir, exist_ok=True)

        for stem, est in batch.estimates.items():
            audio = est["audio"].squeeze(0).detach().cpu()  # [C, T]
            ta.save(os.path.join(log_dir, f"{stem}.flac"), audio, self.inference.fs)

    @torch.inference_mode()
    def chunked_inference(
        self, batch: RawInputType, batch_idx: int = -1, dataloader_idx: int = 0
    ) -> BatchedInputOutput:
        batch = BatchedInputOutput.from_dict(batch)
        
        audio = batch["mixture"]["audio"]
        
        b, c, n_samples = audio.shape
        
        assert b == 1

        fs = self.inference.fs

        chunk_size = int(self.inference.chunk_size_seconds * fs)
        hop_size = int(self.inference.hop_size_seconds * fs)
        
        batch_size = self.inference.batch_size
        
        overlap = chunk_size - hop_size
        
        scaler = chunk_size / (2 * hop_size)

        n_chunks = int(math.ceil(
            (n_samples + 4 * overlap - chunk_size) / hop_size
        )) + 1
        
        pad = (n_chunks - 1) * hop_size + chunk_size - n_samples
        # 'constant' instead of 'reflect' because of padding error
        audio_padded = F.pad(
            audio[0],
            pad=(2*overlap, 2*overlap + pad),
            mode="constant",
            value=0.0
        )
        padded_length = audio_padded.shape[-1]
        
        # Initialize output tensor for overlap-add reconstruction
        output_reconstructed = torch.zeros(c, padded_length, device=self.device, dtype=audio.dtype)
        window = torch.hann_window(chunk_size, device=self.device).reshape(1, chunk_size) / scaler
        
        n_batch = math.ceil(n_chunks / batch_size)

        # Process chunks in batches
        for i in tqdm(range(n_batch)):
            start_chunk = i * batch_size
            end_chunk = min((i + 1) * batch_size, n_chunks)
            current_batch_size = end_chunk - start_chunk
            
            # Create batch of chunks on demand
            batch_chunks = torch.zeros(current_batch_size, c, chunk_size, device=self.device, dtype=audio.dtype)
            
            for j in range(current_batch_size):
                chunk_idx = start_chunk + j
                start_pos = chunk_idx * hop_size + 2 * overlap
                end_pos = start_pos + chunk_size
                
                # Extract chunk directly from padded audio
                if end_pos <= padded_length:
                    batch_chunks[j] = audio_padded[:, start_pos:end_pos]
                else:
                    # Handle edge case for last chunk
                    available = padded_length - start_pos
                    batch_chunks[j, :, :available] = audio_padded[:, start_pos:]
            
            chunked_batch = SimpleishNamespace(
                mixture={
                    "audio": batch_chunks
                },
                query=batch["query"],
                estimates=batch["estimates"]
            )
            
            chunk_output = self.forward(chunked_batch)
            chunk_estimates = chunk_output.estimates["target"]["audio"]
            
            # Apply window and accumulate directly into output tensor
            chunk_estimates = chunk_estimates * window.unsqueeze(0)
            
            # Overlap-add each chunk in the batch
            for j in range(current_batch_size):
                chunk_idx = start_chunk + j
                start_pos = chunk_idx * hop_size + 2 * overlap
                end_pos = start_pos + chunk_size
                
                if end_pos <= padded_length:
                    output_reconstructed[:, start_pos:end_pos] += chunk_estimates[j]
                else:
                    # Handle edge case for last chunk
                    available = padded_length - start_pos
                    output_reconstructed[:, start_pos:] += chunk_estimates[j, :, :available]
            
            del batch_chunks, chunk_estimates
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # remove padding
        output = output_reconstructed[:, 2*overlap: n_samples + 2*overlap].unsqueeze(0)

        stem = batch.metadata["stem"][0]

        batch["estimates"][stem] = {
            "audio": output
        }

        return batch

    def chunked_vdbo_inference(
        self, batch: RawInputType, batch_idx: int = -1, dataloader_idx: int = 0
    ) -> BatchedInputOutput:
        batch = BatchedInputOutput.from_dict(batch)
        
        audio = batch["mixture"]["audio"]
        
        b, c, n_samples = audio.shape
        
        assert b == 1

        fs = self.inference.fs

        chunk_size = int(self.inference.chunk_size_seconds * fs)
        hop_size = int(self.inference.hop_size_seconds * fs)
        
        batch_size = self.inference.batch_size
        
        overlap = chunk_size - hop_size
        
        scaler = chunk_size / (2 * hop_size)

        n_chunks = int(math.ceil(
            (n_samples + 4 * overlap - chunk_size) / hop_size
        )) + 1
        
        pad = (n_chunks - 1) * hop_size + chunk_size - n_samples

        # Use reflect padding as in original but flatten the audio for easier indexing
        audio_padded = F.pad(
            audio[0],
            pad=(2 * overlap, 2 * overlap + pad),
            mode="reflect"
        )
        padded_length = audio_padded.shape[-1]
        
        # Initialize output tensors for each stem (we'll discover stems from first batch)
        output_reconstructed = {}
        window = torch.hann_window(chunk_size, device=self.device).reshape(1, chunk_size) / scaler
        
        n_batch = math.ceil(n_chunks / batch_size)
        
        for i in tqdm(range(n_batch)):
            start_chunk = i * batch_size
            end_chunk = min((i + 1) * batch_size, n_chunks)
            current_batch_size = end_chunk - start_chunk
            
            # Create batch of chunks on demand
            batch_chunks = torch.zeros(current_batch_size, c, chunk_size, device=self.device, dtype=audio.dtype)
            
            for j in range(current_batch_size):
                chunk_idx = start_chunk + j
                start_pos = chunk_idx * hop_size + 2 * overlap
                end_pos = start_pos + chunk_size
                
                # Extract chunk directly from padded audio
                if end_pos <= padded_length:
                    batch_chunks[j] = audio_padded[:, start_pos:end_pos]
                else:
                    # Handle edge case for last chunk
                    available = padded_length - start_pos
                    batch_chunks[j, :, :available] = audio_padded[:, start_pos:]
            
            # Forward pass on current batch
            chunked_batch = SimpleishNamespace(
                mixture={
                    "audio": batch_chunks
                },
                estimates={}
            )
            
            chunk_output = self.forward(chunked_batch)
            
            # Process each stem
            for stem, estimate in chunk_output.estimates.items():
                chunk_estimates = estimate["audio"]  # (batch_size, c, chunk_size)
                
                # Initialize output tensor for this stem if first time seeing it
                if stem not in output_reconstructed:
                    output_reconstructed[stem] = torch.zeros(c, padded_length, device=self.device, dtype=audio.dtype)
                
                # Apply window and accumulate directly into output tensor
                chunk_estimates = chunk_estimates * window.unsqueeze(0)  # Apply window
                
                # Overlap-add each chunk in the batch
                for j in range(current_batch_size):
                    chunk_idx = start_chunk + j
                    start_pos = chunk_idx * hop_size + 2 * overlap
                    end_pos = start_pos + chunk_size
                    
                    if end_pos <= padded_length:
                        output_reconstructed[stem][:, start_pos:end_pos] += chunk_estimates[j]
                    else:
                        # Handle edge case for last chunk
                        available = padded_length - start_pos
                        output_reconstructed[stem][:, start_pos:] += chunk_estimates[j, :, :available]
            
            # Clear GPU memory
            del batch_chunks, chunk_output
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # Extract final outputs for each stem (remove padding)
        for stem, output_tensor in output_reconstructed.items():
            output = output_tensor[:, 2*overlap: n_samples + 2*overlap].unsqueeze(0)
            batch["estimates"][stem] = {
                "audio": output
            }

        return batch


    def on_test_epoch_start(self) -> None:
        self.reset_metrics(mode=OperationMode.TEST)

    def test_step(
        self, batch: RawInputType, batch_idx: int, dataloader_idx: int = 0
    ) -> Any:

        self.model.eval()
        
        if "query" in batch.keys():
            batch = self.chunked_inference(batch, batch_idx, dataloader_idx)
        else:
            batch = self.chunked_vdbo_inference(batch, batch_idx, dataloader_idx)
        
        self.reset_metrics(mode=OperationMode.TEST)
        self.update_metrics(batch, mode=OperationMode.TEST)
        metrics = self.compute_metrics(mode=OperationMode.TEST)
        # metrics["song_id"] = batch.metadata["mix"][0]
        self.log_dict_with_prefix(metrics, OperationMode.TEST, 
                                  on_step=True, on_epoch=False, prog_bar=True)
        self.reset_metrics(mode=OperationMode.TEST)

        # pprint(metrics)

        return batch

    def on_test_epoch_end(self) -> None:
        self.reset_metrics(mode=OperationMode.TEST)

    def set_output_path(self, output_dir: str) -> None:
        self.output_dir = output_dir

    def log_mem(self, tag, every=25, batch_idx=0):
        if batch_idx % every: 
            return
        rss = PROC.memory_info().rss / (1024**2)
        cpu_tensors = sum(1 for o in gc.get_objects() if isinstance(o, torch.Tensor) and not o.is_cuda)
        print(f"[{tag}] RSS={rss:.1f} MB | CPU tensors={cpu_tensors}")

    def predict_step(
        self, batch: RawInputType, batch_idx: int, dataloader_idx: int = 0
    ) -> Any:

        self.model.eval()
        
        if "query" in batch.keys():    
            batch = self.chunked_inference(batch, batch_idx, dataloader_idx)
            
            self.save_to_audio(batch, batch_idx)
        else:
            batch = self.chunked_vdbo_inference(batch, batch_idx, dataloader_idx)
            self.save_vdbo_to_audio(batch, batch_idx)
        #self.log_mem("predict_step_end", every=10, batch_idx=batch_idx)

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = False
    ) -> Any:
        return super().load_state_dict(state_dict, strict=False)

    def log_dict_with_prefix(
        self,
        dict_: Dict[str, torch.Tensor],
        prefix: str,
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> None:

        
        self.log_dict(
            {f"{prefix}/{k}": v for k, v in dict_.items()},
            batch_size=batch_size,
            logger=True,
            sync_dist=True,
            **kwargs,
            # on_step=True,
            # on_epoch=False,
        )

        self.logger.save()
