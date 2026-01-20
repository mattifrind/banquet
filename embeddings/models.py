from torch import nn
import torchaudio as ta
import torch
from hear21passt.base import get_basic_model
from torchvggish import vggish, vggish_input
from transformers import ClapProcessor, ClapModel
import os
import glob
from typing import Optional, Union

class Passt(nn.Module):
    """Standard Passt model for audio embeddings."""
    def __init__(self, original_fs=44100, passt_fs=32000, trainable_backbone=False):
        super().__init__()
        self.passt = get_basic_model(mode="embed_only", arch="openmic")
        self.resample = ta.transforms.Resample(orig_freq=original_fs, new_freq=passt_fs)

        for p in self.passt.parameters():
            p.requires_grad = trainable_backbone

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            x = x.mean(dim=1)

        x = self.resample(x)
        specs = self.passt.mel(x)[..., :998]
        specs = specs[:, None, ...]
        _, z = self.passt.net(specs)
        return z

class TorchVGGish(nn.Module):
    """VGGish model from torchvggish package for audio embeddings."""

    VGGISH_EMB_DIM: int = 128
    VGGISH_FS: int = 16000

    def __init__(
        self,
        original_fs: int = 44100,
        vggish_fs: int = VGGISH_FS,
        device: str = "cpu",
    ):
        super().__init__()
        self.vggish = vggish().eval().to(device)

        self.resample = ta.transforms.Resample(
            orig_freq=original_fs, new_freq=vggish_fs
        ).eval().to(device)

        self.device = device
        for p in self.vggish.parameters():
            p.requires_grad = False

    def _waveform_to_examples(self, wav_1d: torch.Tensor, sr: int):
        """
        Convert a 1-D torch waveform (on CPU) to VGGish examples using torchvggish frontend.
        Returns a torch.FloatTensor of shape (N, 1, 96, 64)
        """
        # vggish_input expects numpy on CPU
        ex = vggish_input.waveform_to_examples(wav_1d.cpu().numpy(), sr)
        assert ex.shape[0] > 0, "No valid examples found"
        assert ex.shape[1] == 1, "Expected channel dimension to be 1"
        assert ex.shape[2] == 96, "Expected height dimension to be 96"
        assert ex.shape[3] == 64, "Expected width dimension to be 64"
        assert len(ex.shape) == 4, "Expected 4D tensor"
        return ex

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: waveform tensor (T,), (B,T) or (B,C,T) at original_fs
        Returns:
            z: (B, D=128) clip-level embedding, averaged over VGGish windows
        """

        B, T = x.shape
        x = x.to(self.device)

        with torch.no_grad():
            x16 = self.resample(x)  # (B, T')

            batch_embeds = []
            for b in range(B):
                # Convert each waveform to log-mel "examples" (N,1,96,64)
                examples = self._waveform_to_examples(x16[b], sr=self.VGGISH_FS).to(self.device)

                if examples.numel() == 0:
                    batch_embeds.append(torch.zeros(self.VGGISH_EMB_DIM, device=self.device))
                    continue

                if hasattr(self.vggish, "postprocess") and self.vggish.postprocess:
                    pproc = self.vggish.pproc
                    pproc._pca_matrix = pproc._pca_matrix.to(self.device)
                    pproc._pca_means = pproc._pca_means.to(self.device)

                emb = self.vggish(examples)  # 128-D per 0.96 s window
                # Aggregate to a single clip embedding (mean over time windows)
                clip_emb = emb.mean(dim=0)
                batch_embeds.append(clip_emb)

            z = torch.stack(batch_embeds, dim=0)  # (B,128)

        return z

class Clap(nn.Module):
    """CLAP model from HuggingFace transformers for audio embeddings."""

    CLAP_EMB_DIM: int = 512
    CLAP_FS: int = 48000

    def __init__(
        self,
        original_fs: int = 44100,
        clap_fs: int = CLAP_FS,
        hf_model_name: str = "laion/clap-htsat-fused",
        device: str = "cpu",
    ):
        super().__init__()

        self.processor = ClapProcessor.from_pretrained(hf_model_name)
        self.model = ClapModel.from_pretrained(hf_model_name).eval().to(device)

        # Resample to 48 kHz (CLAP training/config)
        self.resample = ta.transforms.Resample(
            orig_freq=original_fs, new_freq=clap_fs
        ).eval().to(device)

        self.device = device

        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: waveform tensor (T,), (B,T) or (B,C,T) at original_fs
        Returns:
            z: (B, D=512) clip-level CLAP audio embedding
        """
        if x.dim() == 1:                 # (T,) -> (1,T)
            x = x.unsqueeze(0)
        if x.dim() == 3:                 # (B,C,T) -> (B,T) mono mixdown
            x = x.mean(dim=1)

        x = x.to(self.device)
        with torch.no_grad():
            x48 = self.resample(x)

            # The processor expects a list of 1D CPU arrays; move back to CPU for preprocessing
            audio_list = [x48[b].detach().cpu().numpy() for b in range(x48.size(0))]
            inputs = self.processor(audios=audio_list, sampling_rate=self.CLAP_FS, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            z = self.model.get_audio_features(**inputs)  # (B, 512)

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
            trainable_backbone=trainable_backbone,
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
        import wandb
        run = wandb.init()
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