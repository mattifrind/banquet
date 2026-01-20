import time
import pytorch_lightning as pl
import torch

class TimingCallback(pl.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.epoch_start_time = None
        self.step_start_time = None
        self._step_times = []

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_time = time.time()
        self._step_times = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.step_start_time = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        dt = time.time() - self.step_start_time
        self._step_times.append(dt)
        pl_module.log("time/seconds_per_step", dt, on_step=True, on_epoch=False, prog_bar=False, logger=True, sync_dist=torch.cuda.is_available())

    def on_train_epoch_end(self, trainer, pl_module):
        minutes = (time.time() - self.epoch_start_time) / 60.0
        avg_step = sum(self._step_times) / max(1, len(self._step_times))
        pl_module.log("time/minutes_per_epoch", minutes, on_step=False, on_epoch=True, prog_bar=False, logger=True, sync_dist=torch.cuda.is_available())
        pl_module.log("time/avg_seconds_per_step", avg_step, on_step=False, on_epoch=True, prog_bar=False, logger=True, sync_dist=torch.cuda.is_available())