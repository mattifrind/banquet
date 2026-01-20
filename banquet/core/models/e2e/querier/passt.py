import torch
import torchaudio as ta
from hear21passt.base import get_basic_model
from torch import nn
import glob
import os
import wandb
from typing import Union, Optional

class Passt(nn.Module):

    PASST_EMB_DIM: int = 768
    PASST_FS: int = 32000

    def __init__(
        self,
        original_fs: int=44100,
        passt_fs: int=PASST_FS,
    ):
        super().__init__()

        self.passt = get_basic_model(mode="embed_only", arch="openmic").eval()
        self.resample = ta.transforms.Resample(
            orig_freq=original_fs, new_freq=passt_fs
        ).eval()

        for p in self.passt.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        Forward pass of the PasstWrapper model.

        Args:
            qspec (torch.Tensor): Query spectrogram.
            qaudio (torch.Tensor): Query audio.

        Returns:
            torch.Tensor: Embedding output.
        """
        with torch.no_grad():
            x = torch.mean(x, dim=1)
            x = self.resample(x)

            specs = self.passt.mel(x)[..., :998]
            specs = specs[:, None, ...]
            _, z = self.passt.net(specs)

        return z
    
class SynthPasst(Passt):
    """
    Custom trained Passt model on SynthSOD data. Loads weights either from wandb backend or locally.

    Usage:
        # From a local .ckpt path
        model = SynthPasst(checkpoint_path="/path/to/epochXXX-valaccYYYY.ckpt")

        # Or directly from W&B artifact
        model = SynthPasst(
            wandb_artifact="gebit-org/wandb-registry-model/synth-embedding:v0",
            # optional, passed to wandb.init(...)
            wandb_init_kwargs={"project": "embedding-training"}
        )
    """

    def __init__(
        self,
        *,
        checkpoint_path: Optional[str] = None,
        wandb_artifact: Optional[str] = None,
        map_location: Union[str, torch.device] = "cpu",
        original_fs: int = 44100,
        passt_fs: int = 32000,
        trainable_backbone: bool = False,
        strict: bool = False,
        eval_mode: bool = True,
    ):
        """
        Args:
            checkpoint_path: Path to a Lightning .ckpt file on disk.
            wandb_artifact: If provided, fetches the checkpoint from this W&B artifact
                            (e.g., 'entity/project/artifact_name:version').
            map_location: Device mapping for `torch.load`.
            original_fs, passt_fs, trainable_backbone: forwarded to `Passt` init.
            strict: Whether to enforce that all backbone keys are found when loading.
            eval_mode: If True, sets module to `.eval()` after loading.
        """
        print(f"[SynthPasst] Loading checkpoint...")
        super().__init__(
            original_fs=original_fs,
            passt_fs=passt_fs,
        )

        if (checkpoint_path is None) and (wandb_artifact is None):
            raise ValueError("Provide either `checkpoint_path` or `wandb_artifact`.")

        if wandb_artifact is not None:
            checkpoint_path = self._download_ckpt_from_wandb(
                artifact_spec=wandb_artifact
            )

        ckpt = torch.load(checkpoint_path, map_location=map_location)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        backbone_state = {}
        for k, v in state_dict.items():
            if k.startswith("backbone."):
                new_k = k[len("backbone."):]  # drop prefix
                backbone_state[new_k] = v
        missing, unexpected = self._load_backbone_state(backbone_state, strict=strict)

        if eval_mode:
            self.eval()

        if missing or unexpected:
            # Give a light warning to help debug, but don't crash unless strict=True
            msg = []
            if missing:
                msg.append(f"missing={missing}")
            if unexpected:
                msg.append(f"unexpected={unexpected}")
            print(f"[SynthPasst] Loaded with partial match ({', '.join(msg)}).")

    @staticmethod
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

    def _download_ckpt_from_wandb(self, *, artifact_spec: str) -> str:
        """
        Download a W&B artifact and return a path to a checkpoint file within it.
        """
        run = wandb.run
        if run is None:
            raise RuntimeError("Not in a wandb.run context. Call `wandb.init(...)` first.")
        print(f"[SynthPasst] Downloading checkpoint from W&B artifact: {artifact_spec}")
        print(f"[SynthPasst] Using run id: {run.id}")
        artifact = run.use_artifact(artifact_spec, type="model")
        artifact_dir = artifact.download()
        ckpt_path = self._find_ckpt_file(artifact_dir)
        return ckpt_path

    def _load_backbone_state(self, backbone_state: dict[str, torch.Tensor], strict: bool) -> tuple[list[str], list[str]]:
        """
        Load the filtered backbone state_dict into this module.
        """
        # Make sure keys like 'passt.net.*', 'passt.mel.*', 'resample.*' are accepted by this instance.
        missing_keys, unexpected_keys = self.load_state_dict(backbone_state, strict=strict)
        return missing_keys, unexpected_keys