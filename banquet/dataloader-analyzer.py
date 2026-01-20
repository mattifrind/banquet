from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from typing import List
import torch
from tqdm import tqdm
import pytorch_lightning as pl
from typing import Optional
from train import _load_config, _build_datamodule
import concurrent.futures

def _dbfs(x: torch.Tensor, eps: float = 1e-12) -> float:
    x = x.float()
    rms = torch.sqrt(torch.mean(x**2) + eps)
    return float(20.0 * torch.log10(rms + eps))

def _metadata_get(meta: Any, key: str, idx: int) -> Optional[Any]:
    if meta is None: return None
    if isinstance(meta, (list, tuple)):
        return meta[idx].get(key) if (idx < len(meta) and isinstance(meta[idx], dict)) else None
    if isinstance(meta, dict):
        v = meta.get(key)
        return v[idx] if isinstance(v, (list, tuple)) and idx < len(v) else v
    return None

def _batch_size(batch: Dict) -> int:
    if "mixture" in batch and isinstance(batch["mixture"].get("audio", None), torch.Tensor):
        return int(batch["mixture"]["audio"].shape[0])
    if "sources" in batch:
        for v in batch["sources"].values():
            if isinstance(v, dict) and isinstance(v.get("audio", None), torch.Tensor):
                return int(v["audio"].shape[0])
    meta = batch.get("metadata")
    if isinstance(meta, (list, tuple)): return len(meta)
    if isinstance(meta, dict):
        for v in meta.values():
            if isinstance(v, (list, tuple)): return len(v)
    raise RuntimeError("Could not infer batch size.")

def _target_waveform(batch: Dict, stem: Optional[str], i: int) -> Optional[torch.Tensor]:
    # Prefer the target stem; fall back to mixture if missing.
    if stem and "sources" in batch:
        sd = batch["sources"].get(stem)
        if isinstance(sd, dict) and isinstance(sd.get("audio", None), torch.Tensor):
            x = sd["audio"]
            if x.dim() >= 1 and i < x.shape[0]:
                return x[i]
    if "mixture" in batch and isinstance(batch["mixture"].get("audio", None), torch.Tensor):
        x = batch["mixture"]["audio"]
        if x.dim() >= 1 and i < x.shape[0]:
            return x[i]
    return None

def _meanable_wave(w: torch.Tensor) -> torch.Tensor:
    # If shape [C,T], average channels; else flatten.
    if w.dim() == 2 and w.shape[0] <= 8:
        return w.mean(dim=0)
    return w.reshape(-1)

def _iter_loaders(obj) -> List[Tuple[str, torch.utils.data.DataLoader]]:
    if isinstance(obj, (list, tuple)):
        return [(f"loader[{i}]", dl) for i, dl in enumerate(obj)]
    return [("loader", obj)]


def _process_batch(batch, max_items_per_batch):
    local_counts = defaultdict(int)
    local_sum_db = defaultdict(float)
    local_total = 0
    B = _batch_size(batch)
    n = min(B, max_items_per_batch or B)
    for i in range(n):
        stem = _metadata_get(batch.get("metadata"), "stem", i)
        if stem is None:
            continue
        wav = _target_waveform(batch, stem, i)
        if isinstance(wav, torch.Tensor):
            db = _dbfs(_meanable_wave(wav))
            local_counts[stem] += 1
            local_sum_db[stem] += db
            local_total += 1
    return local_counts, local_sum_db, local_total

def _accumulate(split_name: str, loader, limit_batches: Optional[int], max_items_per_batch: Optional[int]):
    counts = defaultdict(int)
    sum_db = defaultdict(float)
    total = 0
    seen_batches = 0
    batches = []
    for _lname, dl in _iter_loaders(loader):
        for batch in tqdm(dl, desc=f"[{split_name}] {_lname}", unit="batch", total=limit_batches):
            batches.append(batch)
            seen_batches += 1
            if limit_batches is not None and seen_batches >= limit_batches:
                break
    # Multithreaded processing
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [executor.submit(_process_batch, batch, max_items_per_batch) for batch in batches]
        for future in concurrent.futures.as_completed(futures):
            local_counts, local_sum_db, local_total = future.result()
            for stem, c in local_counts.items():
                counts[stem] += c
            for stem, sdb in local_sum_db.items():
                sum_db[stem] += sdb
            total += local_total
    return counts, sum_db, total

def _print_table(title: str, counts: Dict[str,int], sum_db: Dict[str,float], total: int):
    print(f"\n[{title}] total_items={total}")
    if total == 0:
        print("  (no items)")
        return
    rows = []
    for stem, c in counts.items():
        mean_db = (sum_db[stem] / c) if c > 0 else float("nan")
        share = (100.0 * c / total) if total else 0.0
        rows.append((stem, c, share, mean_db))
    rows.sort(key=lambda r: (-r[1], r[0]))
    # compact, fixed-width
    print(f"{'stem':<18}{'count':>8}{'share%':>8}{'avg dBFS':>12}")
    for stem, c, s, m in rows:
        print(f"{stem:<18}{c:>8}{s:>7.1f}%{m:>12.2f}")

def _print_compare(train_counts: Dict[str,int], val_counts: Dict[str,int]):
    stems = sorted(set(train_counts) | set(val_counts))
    if not stems:
        print("\n[COMPARE] no stems to compare.")
        return
    print("\n[COMPARE] train vs val (counts)")
    print(f"{'stem':<18}{'train':>8}{'val':>8}{'Δ(val-train)':>14}")
    for s in stems:
        tr = train_counts.get(s, 0)
        va = val_counts.get(s, 0)
        print(f"{s:<18}{tr:>8}{va:>8}{(va - tr):>14}")

@torch.no_grad()
def summarize_stem_distribution(
    config_path: str,
    num_train_batches: Optional[int] = None,  # None = all
    num_val_batches: Optional[int] = None,    # None = all
    max_items_per_batch: Optional[int] = None # None = all
) -> None:
    config = _load_config(config_path)
    pl.seed_everything(getattr(config, "seed", 0), workers=True)
    torch.set_num_threads(1)
    dm = _build_datamodule(config)
    for stage in ("fit", "validate"):
        try: dm.setup(stage=stage)
        except Exception: pass

    tr_counts, tr_sumdb, tr_total = _accumulate("train", dm.train_dataloader(), num_train_batches, max_items_per_batch)
    va_counts, va_sumdb, va_total = _accumulate("val", dm.val_dataloader(), num_val_batches, max_items_per_batch)

    _print_table("TRAIN", tr_counts, tr_sumdb, tr_total)
    _print_table("VAL",   va_counts, va_sumdb, va_total)
    _print_compare(tr_counts, va_counts)

if __name__ == "__main__":
    import fire

    fire.Fire()