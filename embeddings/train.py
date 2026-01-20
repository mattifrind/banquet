import os
import argparse
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import lightning as L
from lightning.pytorch.loggers import WandbLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.strategies import DDPStrategy

from models import Passt
from EmbeddingDataset import create_datasets


class SynthPastEmbeddings(L.LightningModule):
    """Fine-tunable Passt-based model for instrument classification from audio embeddings."""
    def __init__(
        self,
        num_classes: int,
        class_names: Optional[list] = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.backbone = Passt(trainable_backbone=True)
        emb_dim = getattr(Passt, "PASST_EMB_DIM", 768)  
        self.head = nn.Linear(emb_dim, num_classes)

        self.criterion = nn.CrossEntropyLoss()

        self.backbone.train()

        # Simple running stats
        self.train_acc = 0.0
        self.train_seen = 0
        self.val_acc = 0.0
        self.val_seen = 0
        self.test_acc = 0.0
        self.test_seen = 0

        # Per-class stats
        self.train_class_correct = None
        self.train_class_total = None
        self.val_class_correct = None
        self.val_class_total = None
        self.test_class_correct = None
        self.test_class_total = None

        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs

        self.class_names = class_names

    def forward(self, wav):  # wav: (B, T) or (T,)
        z = self.backbone(wav)             # (B, emb_dim)
        logits = self.head(z)              # (B, num_classes)
        return logits

    def _step(self, batch, stage: str):
        x = batch["audio"]                 # (B, T)
        y = batch["instrument_id"].long()  # (B,)

        logits = self(x)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=-1)
        correct = (preds == y).sum().item()
        total = y.numel()
        acc = correct / max(total, 1)

        self.log(f"{stage}/loss", loss, prog_bar=(stage != "test"), on_step=True, on_epoch=True, sync_dist=True)
        self.log(f"{stage}/acc", acc, prog_bar=(stage != "test"), on_step=True, on_epoch=True, sync_dist=True)

        num_classes = self.hparams.num_classes
        for i in range(num_classes):
            mask = (y == i)
            class_total = mask.sum().item()
            class_correct = ((preds == y) & mask).sum().item()
            if stage == "train":
                self.train_class_total[i] += class_total
                self.train_class_correct[i] += class_correct
            elif stage == "val":
                self.val_class_total[i] += class_total
                self.val_class_correct[i] += class_correct
            else:
                self.test_class_total[i] += class_total
                self.test_class_correct[i] += class_correct

        if stage == "train":
            self.train_acc += correct
            self.train_seen += total
        elif stage == "val":
            self.val_acc += correct
            self.val_seen += total
        else:
            self.test_acc += correct
            self.test_seen += total

        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def on_train_epoch_start(self):
        self.train_acc = 0.0
        self.train_seen = 0
        num_classes = self.hparams.num_classes
        self.train_class_correct = [0 for _ in range(num_classes)]
        self.train_class_total = [0 for _ in range(num_classes)]

    def on_train_epoch_end(self):
        if self.train_seen > 0:
            self.print(f"[train] epoch {self.current_epoch}: acc={self.train_acc/self.train_seen:.4f}")
            # Log per-class accuracy to wandb
            for i, cname in enumerate(self.class_names):
                total = self.train_class_total[i]
                correct = self.train_class_correct[i]
                acc = correct / max(total, 1)
                self.log(f"train/acc_{cname}", acc, on_epoch=True, sync_dist=True)

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def on_validation_epoch_start(self):
        self.val_acc = 0.0
        self.val_seen = 0
        num_classes = self.hparams.num_classes
        self.val_class_correct = [0 for _ in range(num_classes)]
        self.val_class_total = [0 for _ in range(num_classes)]

    def on_validation_epoch_end(self):
        if self.val_seen > 0:
            self.print(f"[val]   epoch {self.current_epoch}: acc={self.val_acc/self.val_seen:.4f}")
            for i, cname in enumerate(self.class_names):
                total = self.val_class_total[i]
                correct = self.val_class_correct[i]
                acc = correct / max(total, 1)
                self.log(f"val/acc_{cname}", acc, on_epoch=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def on_test_epoch_start(self):
        self.test_acc = 0.0
        self.test_seen = 0
        num_classes = self.hparams.num_classes
        self.test_class_correct = [0 for _ in range(num_classes)]
        self.test_class_total = [0 for _ in range(num_classes)]

    def on_test_epoch_end(self):
        if self.test_seen > 0:
            self.print(f"[test]  final: acc={self.test_acc/self.test_seen:.4f}")
            for i, cname in enumerate(self.class_names):
                total = self.test_class_total[i]
                correct = self.test_class_correct[i]
                acc = correct / max(total, 1)
                self.log(f"test/acc_{cname}", acc, on_epoch=True, sync_dist=True)

    def configure_optimizers(self):
        optim_groups = [
            {"params": self.backbone.parameters(), "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": self.head.parameters(),     "lr": self.lr, "weight_decay": self.weight_decay},
        ]
        optimizer = optim.AdamW(optim_groups)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_epochs
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


def main(args):
    L.seed_everything(args.seed, workers=True)

    print("Creating datasets...")
    train_ds, val_ds, test_ds = create_datasets(
        root=args.data_root,
        val_fraction=args.val_fraction,
        seed=args.seed,
        normalize=args.normalize_audio,
        weighted_sampling=args.weighted_sampling
    )

    class_names = train_ds.instruments
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    print("Creating dataloaders...")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    print("Initializing Model")
    model = SynthPastEmbeddings(
        num_classes=num_classes,
        class_names=class_names,
        max_epochs=args.max_epochs,
    )

    # Loggers & callbacks
    print("Initializing loggers...")
    tb_logger = WandbLogger(project="embedding-training", save_dir=args.out_dir, log_model="all")
    csv_logger = CSVLogger(save_dir=args.out_dir, name="csv")

    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(args.out_dir, "ckpts"),
        filename="epoch{epoch:03d}-valacc{val_acc:.4f}",
        monitor="val/acc",
        mode="max",
        save_top_k=3,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval="step")
    es_cb = EarlyStopping(monitor="val/acc", mode="max", patience=args.early_stop_patience)

    strategy = "auto"
    if args.devices and args.devices > 1:
        strategy = DDPStrategy(find_unused_parameters=False)

    print("Setting up trainer...")
    trainer = L.Trainer(
        default_root_dir=args.out_dir,
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices if args.devices else "auto",
        precision=args.precision,
        logger=[tb_logger, csv_logger],
        callbacks=[ckpt_cb, lr_cb, es_cb],
        gradient_clip_val=args.grad_clip,
        deterministic=True,
        strategy=strategy,
        log_every_n_steps=50,
        enable_progress_bar=True,
    )

    print("Fitting...")
    trainer.fit(model, train_loader, val_loader)
    print("Testing...")
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")
    print("Finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Folder with *_train.npz and *_test.npz files.")
    parser.add_argument("--out_dir", type=str, default="./runs/passt_ft")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--normalize_audio", action="store_true", help="Peak-normalize input waveforms per example.")
    parser.add_argument("--max_epochs", type=int, default=30)
    parser.add_argument("--precision", type=str, default="16-mixed", choices=["32-true", "16-mixed", "bf16-mixed"])
    parser.add_argument("--accelerator", type=str, default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--devices", type=int, default=None, help="Number of devices (e.g., GPUs) to use.")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--early_stop_patience", type=int, default=8)
    parser.add_argument("--weighted_sampling", type=bool, default=False, help="Sample instruments equally during training.")
    args = parser.parse_args()
    main(args)