import os
import glob
from typing import List, Tuple, Optional, Dict
import numpy as np
import torch
from torch.utils.data import Dataset

def _instrument_from_path(path: str) -> str:
    """
    Extract instrument name from '<instrument>_<split>.npy'.
    """
    base = os.path.splitext(os.path.basename(path))[0]
    for suf in ("_train", "_val", "_test"):
        if base.endswith(suf):
            return base[: -len(suf)]
    return base

class EmbeddingDataset(Dataset):
    """
    Lazy-loading dataset for audio-embedding training/validation/testing from .npy files (memmapped).
    One .npy per instrument+split: '<instrument>_<split>.npy', shape (N, T) or (N, C, T), dtype float32.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",          # 'train' | 'val' | 'test'
        val_fraction: float = 0.1,     # used only if no *_val.npy exists and split in {'train','val'}
        seed: int = 42,
        normalize: bool = False,
        weighted_sampling: bool = False,  # if True, sample instruments equally regardless of data amount
    ):
        assert split in {"train", "val", "test"}
        assert 0.0 <= val_fraction < 1.0
        self.root = root
        self.split = split
        self.val_fraction = val_fraction
        self.seed = seed
        self.normalize = normalize
        self.weighted_sampling = weighted_sampling

        pattern = os.path.join(root, f"*_{split}.npy")
        candidate_files = sorted(glob.glob(pattern))

        # If we're in train/val and no *_val.npy exist, we will split from *_train.npy
        need_on_the_fly_val = False
        if split == "val" and len(candidate_files) == 0:
            candidate_files = sorted(glob.glob(os.path.join(root, "*_train.npy")))
            need_on_the_fly_val = True

        if len(candidate_files) == 0:
            raise FileNotFoundError(f"No .npy files found for split '{split}' in: {root}")

        self._files: List[Dict] = []
        for path in candidate_files:
            inst = _instrument_from_path(path)
            # Get shape info without loading full array
            mm = np.load(path, mmap_mode="r")
            try:
                shape = tuple(int(x) for x in mm.shape)
                if len(shape) < 2:
                    raise ValueError(f"Expected at least 2D array (N,T) in {path}, got shape {shape}")
                N = shape[0]
                self._files.append(dict(
                    path=path,
                    n=N,
                    instrument=inst,
                    shape=shape,
                ))
            finally:
                del mm

        self.instruments = sorted({f["instrument"] for f in self._files})
        print("Instruments found:", self.instruments)

        # Build the global index of (file_idx, row_idx) according to split logic
        file_row_pairs: List[Tuple[int, int]] = []

        if self.split in {"train", "val"} and need_on_the_fly_val:
            # We have only *_train.npy files on disk; deterministically split them into train/val
            all_pairs: List[Tuple[int, int]] = []
            for fidx, f in enumerate(self._files):
                for r in range(f["n"]):
                    all_pairs.append((fidx, r))
            rng = np.random.RandomState(self.seed)
            perm = rng.permutation(len(all_pairs))
            val_count = int(round(self.val_fraction * len(all_pairs)))
            val_idx_set = set(perm[:val_count])
            train_idx_set = set(perm[val_count:])
            chosen_set = train_idx_set if self.split == "train" else val_idx_set
            for i, pair in enumerate(all_pairs):
                if i in chosen_set:
                    file_row_pairs.append(pair)
        else:
            for fidx, f in enumerate(self._files):
                for r in range(f["n"]):
                    file_row_pairs.append((fidx, r))

        self._index: List[Tuple[int, int]] = file_row_pairs

        # per-worker memmap handles, created on first use in that worker
        self._mmaps: List[Optional[np.ndarray]] = [None] * len(self._files)

        # For weighted sampling: group indices by instrument
        if self.weighted_sampling:
            self._instrument_indices: Dict[str, List[int]] = {}
            for idx, (fidx, ridx) in enumerate(self._index):
                inst = self._files[fidx]["instrument"]
                if inst not in self._instrument_indices:
                    self._instrument_indices[inst] = []
                self._instrument_indices[inst].append(idx)
            self._rng = np.random.RandomState(self.seed)

    def _get_mmap(self, fidx: int) -> np.ndarray:
        mm = self._mmaps[fidx]
        if mm is None:
            path = self._files[fidx]["path"]
            mm = np.load(path, mmap_mode="r")   # shape (N, T) or (N, C, T)
            self._mmaps[fidx] = mm
        return mm

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        if self.weighted_sampling:
            # Choose instrument uniformly at random, then sample from that instrument
            instrument = self._rng.choice(self.instruments)
            actual_idx = self._rng.choice(self._instrument_indices[instrument])
        else:
            actual_idx = idx
            
        fidx, ridx = self._index[actual_idx]
        f = self._files[fidx]

        mm = self._get_mmap(fidx)
        audio_np = mm[ridx]
        audio = torch.from_numpy(audio_np.astype(np.float32, copy=False))

        if self.normalize:
            peak = torch.maximum(torch.tensor(1e-9, dtype=audio.dtype), audio.abs().max())
            audio = audio / peak

        instrument_name = f["instrument"]

        item = {
            "audio": audio,
            "instrument": instrument_name,
            "instrument_id": self.instruments.index(instrument_name),
        }
        return item

    def close(self):
        """No persistent resources to close; memmaps live per worker."""
        pass


def create_datasets(
    root: str,
    val_fraction: float = 0.1,
    seed: int = 42,
    normalize: bool = False,
    weighted_sampling: bool = False,
):
    print("Creating train dataset...")
    train_ds = EmbeddingDataset(
        root=root, split="train", val_fraction=val_fraction, seed=seed,normalize=normalize, weighted_sampling=weighted_sampling
    )
    print("Creating val dataset...")
    val_ds = EmbeddingDataset(
        root=root, split="val", val_fraction=val_fraction, seed=seed, normalize=normalize, weighted_sampling=weighted_sampling
    )
    print("Creating test dataset...")
    test_ds = EmbeddingDataset(
        root=root, split="test", val_fraction=val_fraction, seed=seed, normalize=normalize, weighted_sampling=weighted_sampling
    )
    assert train_ds.instruments == val_ds.instruments == test_ds.instruments, "Instrument lists do not match!"
    return train_ds, val_ds, test_ds