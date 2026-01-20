from __future__ import annotations
from typing import Dict, List, Literal, Tuple
import math
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import numpy as np
from tqdm.notebook import tqdm

def compute_embeddings(npy_file, model, batch_size = 10, device="cpu"):
    """Compute audio embeddings using a pre-trained model.

    Args:
        npy_file (_type_): _path to npy file containing audio data
        model (_type_): _pre-trained audio model for embedding extraction

    Returns:
        _type_: _tensor containing audio embeddings with shape (N, D)
    """
    audios = np.load(npy_file, allow_pickle=True)
    embeddings = []

    batches = [audios[i:i + batch_size] for i in range(0, len(audios), batch_size)]

    for batch in tqdm(batches):
        audio_tensor = torch.tensor(np.array(batch, dtype=np.float32), dtype=torch.float32)
        audio_tensor = audio_tensor.to(device)
        output = model(audio_tensor)
        embeddings.append(output)

    embeddings = torch.cat(embeddings, dim=0)
    embeddings = embeddings.view(embeddings.size(0), -1)
    embeddings = embeddings.cpu()
    return embeddings

def _stack_normalize(
    embeddings: Dict[str, torch.Tensor],
    center_and_scale: bool = True,
) -> Tuple[torch.Tensor, List[str], List[str], torch.Tensor]:
    """
    Returns:
      Xn: [N, D] normalized features (or raw if center_and_scale=False)
      y:  list[str] label per row
      instruments: sorted unique labels (class order)
      y_int: [N] int labels aligned to `instruments`
    """
    if not embeddings:
        raise ValueError("`embeddings` is empty.")
    X_list, y = [], []
    for inst, vecs in embeddings.items():
        for v in vecs:
            v = v.detach()
            X_list.append(v)
            y.append(inst)
    if not X_list:
        raise ValueError("No tensors found in `embeddings`.")

    X = torch.stack(X_list, dim=0).float()  # [N, D]
    if center_and_scale:
        mean = X.mean(dim=0, keepdim=True)
        std = X.std(dim=0, keepdim=True).clamp_min(1e-8)
        Xn = (X - mean) / std
    else:
        Xn = X

    instruments = sorted(set(y))
    cls2idx = {c: i for i, c in enumerate(instruments)}
    y_int = torch.tensor([cls2idx[c] for c in y], dtype=torch.long)
    return Xn, y, instruments, y_int


def project_and_plot_2d(
    embeddings: Dict[str, List[torch.Tensor]],
    method: Literal["pca", "tsne"] = "pca",
    center_and_scale: bool = True,
    random_state: int = 42,
    ax=None,
    alpha: float = 0.6,
    s: float = 24.0,
    model_name: str = "",
):
    """
    Computes a 2D projection and draws a labeled scatter plot.

    Returns
    -------
    Z: torch.Tensor [N, 2] 2D coordinates
    y: list[str] labels per sample
    instruments: list[str] class order
    ax: the matplotlib Axes used
    """

    Xn, y, instruments, y_int = _stack_normalize(embeddings, center_and_scale=center_and_scale)

    if method == "pca":
        # PCA via SVD
        U, S, _ = torch.linalg.svd(Xn, full_matrices=False)
        Z = (U[:, :2] * S[:2])  # [N, 2]
    elif method == "tsne":
        Z_np = TSNE(
            n_components=2,
            perplexity=30.0,
            learning_rate=200.0,
            init="pca",
            random_state=random_state,
            metric="euclidean",
            n_iter=1000,
            verbose=0,
        ).fit_transform(Xn.cpu().numpy())
        Z = torch.from_numpy(Z_np).to(Xn.dtype)
    else:
        raise ValueError("`method` must be 'pca' or 'tsne'.")

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5), dpi=120)

    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
        "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    ]
    colors = [palette[i % len(palette)] for i in range(len(instruments))]

    Z_np = Z.cpu().numpy()
    for k, inst in enumerate(instruments):
        idx = (y_int == k).cpu().numpy().astype(bool)
        ax.scatter(
            Z_np[idx, 0], Z_np[idx, 1],
            s=s, alpha=alpha, label=inst,
            edgecolor="white", linewidth=0.5, color=colors[k],
        )

    # SHOW centroids
    K = len(instruments)
    centroids = []
    for k in range(K):
        idx = (y_int == k).nonzero(as_tuple=True)[0]
        if idx.numel():
            centroids.append(Z[idx].mean(dim=0))
        else:
            centroids.append(torch.tensor([float("nan"), float("nan")], dtype=Z.dtype))
    C = torch.stack(centroids, dim=0).cpu().numpy()
    ax.scatter(C[:, 0], C[:, 1], s=120, marker="X", edgecolor="black", linewidth=1.0,
                color="none", label="centroid")

    # LABEL centroids
    for k, inst in enumerate(instruments):
        ax.annotate(inst, (C[k, 0], C[k, 1]), xytext=(0, 10), textcoords="offset points",
                    fontsize=8, weight="bold", horizontalalignment="center", verticalalignment="center")

    # LABEL axes & legend
    ax.set_xlabel(f"{method.upper()}-1")
    ax.set_ylabel(f"{method.upper()}-2")
    ax.set_title(f"{model_name} ({method.upper()} Projection)" if model_name else f"Instrument Embeddings — 2D Projection ({method.upper()})")
    ax.legend(frameon=True, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    ax.grid(True, alpha=0.2)

    return Z, y, instruments, ax

def project_and_plot_2d_pca_grouped(main_embeddings: Dict[str, List[torch.Tensor]],
                                     reference_embeddings: Dict[str, List[torch.Tensor]], 
                                     center_and_scale: bool = True,
                                     show_main: bool = True,
                                     ax=None, 
                                     alpha: float = 0.8, 
                                     title: str = "",
                                     s: float = 24.0):
    """
    Computes a 2D pca projection of main embeddings. Draws the centroids of the main embeddings and overlays the projected reference embeddings.
    """
    Xn_main, _, instruments_main, y_int_main = _stack_normalize(main_embeddings, center_and_scale=center_and_scale)
    Xn_ref, y_ref, _, _ = _stack_normalize(reference_embeddings, center_and_scale=center_and_scale)
    # 2D projection via PCA on main embeddings
    U, S, Vt = torch.linalg.svd(Xn_main, full_matrices=False)
    Z_main = (U[:, :2] * S[:2])  # [N, 2]
    # Project reference embeddings onto the same PCA space
    Z_ref = (Xn_ref - Xn_main.mean(dim=0)) @ Vt[:2, :].T  # [N_ref, 2]
    # Plot
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5), dpi=120)
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
        "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    ]
    colors = [palette[i % len(palette)] for i in range(len(instruments_main))]
    Z_main_np = Z_main.cpu().numpy()
    if show_main:
        for k, inst in enumerate(instruments_main):
            idx = (y_int_main == k).cpu().numpy().astype(bool)
            ax.scatter(
                Z_main_np[idx, 0], Z_main_np[idx, 1],
                s=s, alpha=alpha*0.2,
                edgecolor="white", linewidth=0.5, color=colors[k],
            )

    # SHOW centroids of main embeddings
    K = len(instruments_main)
    centroids = []
    for k in range(K):
        idx = (y_int_main == k).nonzero(as_tuple=True)[0]
        if idx.numel():
            centroids.append(Z_main[idx].mean(dim=0))
        else:
            centroids.append(torch.tensor([float("nan"), float("nan")], dtype=Z_main.dtype))
    C = torch.stack(centroids, dim=0).cpu().numpy()
    ax.scatter(C[:, 0], C[:, 1], s=70, marker="X", edgecolor="black", linewidth=1.0,
                color="none", label="centroid")
    
    # label centroids
    for k, inst in enumerate(instruments_main):
        ax.annotate(inst, (C[k, 0], C[k, 1]), xytext=(0, 12), textcoords="offset points",
                    fontsize=8, horizontalalignment="center", verticalalignment="center")
        
    # Overlay reference embeddings
    Z_ref_np = Z_ref.cpu().numpy()
    ax.scatter(Z_ref_np[:, 0], Z_ref_np[:, 1],
        s=s, alpha=1, label=f"Beethoven Embeddings",
        marker="o",edgecolor="black", linewidth=0.5,
    )
    # label reference embeddings
    for i in range(Z_ref_np.shape[0]):
        ax.annotate(y_ref[i], (Z_ref_np[i, 0], Z_ref_np[i, 1]), xytext=(0, 8), textcoords="offset points",
                    fontsize=8, color="blue", horizontalalignment="center", verticalalignment="center")
    ax.set_xlabel("PCA-1")
    ax.set_ylabel("PCA-2")
    ax.set_title(title if title else "Instrument Embeddings — 2D Projection (PCA)")
    ax.legend(frameon=True, fontsize=12, ncol=2)
    ax.grid(True, alpha=0.2)
    return ax

def compute_centroids(
    embeddings: Dict[str, List[torch.Tensor]],
    center_and_scale: bool = True,
) -> torch.Tensor:
    """
    Computes class centroids in the normalized space.

    Returns:
      centroids: torch.Tensor [K, D]
    """
    Xn, y, instruments, y_int = _stack_normalize(embeddings, center_and_scale=center_and_scale)
    K = len(instruments)

    centroids = torch.stack([Xn[y_int == k].mean(dim=0) for k in range(K)], dim=0)
    return centroids

def compute_mean_centroids_distance(
    embeddings: Dict[str, List[torch.Tensor]],
    centroids: torch.Tensor,
    center_and_scale: bool = True,
) -> Dict[str, float]:
    """
    Computes the mean distance from each embedding to its class centroid.

    Returns a dict with:
      - per_class: {name: mean_distance}
    """
    Xn, y, instruments, y_int = _stack_normalize(embeddings, center_and_scale=center_and_scale)
    K = len(instruments)

    mean_distances = {}
    for k, name in enumerate(instruments):
        Xk = Xn[y_int == k]
        if Xk.shape[0] == 0:
            mean_distances[name] = float("nan")
            continue
        dists = torch.linalg.norm(Xk - centroids[k].unsqueeze(0), dim=1)  # [Nk]
        mean_distance = dists.mean().item()
        mean_distances[name] = mean_distance

    return mean_distances

def compute_separation_metrics(
    embeddings: Dict[str, List[torch.Tensor]],
    center_and_scale: bool = True,
) -> Dict[str, object]:
    """
    Computes cluster separation metrics in the ORIGINAL (normalized) space.

    Returns a dict with:
      - silhouette (↑, [-1,1])
      - davies_bouldin (↓, [0,inf))
      - calinski_harabasz (↑)
      - fisher_ratio (↑, >=0)
      - mean_centroid_distance (↑)
      - per_class: {name: {count, intra_mse}}
      - centroids: torch.Tensor [K, D] in original (normalized) space
    """
    Xn, y, instruments, y_int = _stack_normalize(embeddings, center_and_scale=center_and_scale)
    K = len(instruments)

    centroids = torch.stack([Xn[y_int == k].mean(dim=0) for k in range(K)], dim=0)

    # ---- per-class intra scatter (MSE to centroid)
    intra = {}
    for k, name in enumerate(instruments):
        Xk = Xn[y_int == k]
        if Xk.shape[0] == 0:
            intra[name] = {"count": 0, "intra_mse": float("nan")}
            continue
        mse = ((Xk - centroids[k])**2).sum(dim=1).mean().item()
        intra[name] = {"count": int(Xk.shape[0]), "intra_mse": mse}

    # ---- mean pairwise centroid distance & Fisher-like ratio
    with torch.no_grad():
        diffs = centroids.unsqueeze(1) - centroids.unsqueeze(0)  # [K,K,D]
        dist_mat = torch.linalg.norm(diffs, dim=-1)              # [K,K]
        mean_centroid_distance = (
            dist_mat[~torch.eye(K, dtype=torch.bool)].mean().item() if K > 1 else 0.0
        )

        # sum of squared distances to own centroid
        within = 0.0
        for k in range(K):
            Xk = Xn[y_int == k]
            if Xk.shape[0] == 0:
                continue
            within += ((Xk - centroids[k])**2).sum().item()

        # between scatter (weighted centroid spread around global mean)
        Nk = torch.tensor([(y_int == k).sum().item() for k in range(K)], dtype=torch.float)
        mu = (centroids * (Nk / Nk.sum()).unsqueeze(1)).sum(dim=0, keepdim=True)
        between = (Nk.unsqueeze(1) * (centroids - mu).pow(2)).sum().item()
        fisher_ratio = (between / (within + 1e-12)) if within > 0 else float("inf")

    silhouette = float("nan")
    davies_bouldin = float("nan")
    calinski_harabasz = float("nan")
    if K >= 2 and Xn.shape[0] > K:
        X_np = Xn.cpu().numpy()
        y_np = y_int.cpu().numpy()
        silhouette = float(silhouette_score(X_np, y_np))
        davies_bouldin = float(davies_bouldin_score(X_np, y_np))
        calinski_harabasz = float(calinski_harabasz_score(X_np, y_np))

    return {
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "calinski_harabasz": calinski_harabasz,
        "fisher_ratio": fisher_ratio,
        "mean_centroid_distance": mean_centroid_distance,
        "per_class": intra,
        "centroids": centroids,
        "labels": {
            "y": y,
            "instruments": instruments,
            "y_int": y_int,
        },
    }

def plot_separation_metrics(metrics_by_class,
                            sort_by: str = "silhouette",
                            figsize=(16, 10),
                            value_fmt: str = ".3f"):
    metrics_cfg = [
        ("silhouette", "Silhouette Score", "up"),
        ("davies_bouldin", "Davies-Bouldin Score", "down"),
        ("calinski_harabasz", "Calinski-Harabasz Score", "up"),
        ("fisher_ratio", "Fisher Ratio", "up"),
        ("mean_centroid_distance", "Mean Centroid Distance", "up"),
    ]
    instruments = list(metrics_by_class.keys())

    def get_col(metric):
        vals = []
        for inst in instruments:
            v = metrics_by_class.get(inst, {}).get(metric, np.nan)
            vals.append(np.nan if v is None else float(v))
        return np.array(vals, dtype=float)

    sort_metric = sort_by
    direction = next((d for m, _, d in metrics_cfg if m == sort_metric), "up")
    sort_vals = get_col(sort_metric)

    if np.all(np.isnan(sort_vals)):
        order = np.arange(len(instruments))
    else:
        # up = larger is better => descending; down => ascending
        order = np.argsort(sort_vals)
        if direction == "up":
            order = order[::-1]

    instruments = [instruments[i] for i in order]

    fig, axes = plt.subplots(3, 2, figsize=figsize, constrained_layout=True)
    axes = axes.ravel()

    for ax, (metric, title, better_dir) in zip(axes, metrics_cfg):
        vals = get_col(metric)[order]
        x = np.arange(len(instruments))
        bars = ax.bar(x, vals)

        # Mean line
        finite_vals = vals[np.isfinite(vals)]
        if finite_vals.size > 0:
            m = np.nanmean(vals)
            ax.axhline(m, linestyle="--", linewidth=1, alpha=0.8)
            ax.text(0.99, 0.98, f"mean={m:{value_fmt}}", ha="right", va="top",
                    transform=ax.transAxes, fontsize=9)

        # Labels on bars
        for b, v in zip(bars, vals):
            if math.isfinite(v):
                ax.text(b.get_x() + b.get_width()/2.0, b.get_height(),
                        f"{v:{value_fmt}}", ha="center", va="bottom", fontsize=8, rotation=0)

        # Titles with direction cues
        arrow = "↑" if better_dir == "up" else "↓"
        ax.set_title(f"{title}   (better: {arrow})", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(instruments, rotation=30, ha="right")
        ax.grid(True, axis="y", alpha=0.25)

        if np.all(finite_vals >= 0) and finite_vals.size > 0:
            ymax = np.nanmax(vals)
            ax.set_ylim(0, ymax * 1.15 if ymax > 0 else 1)
        if metric == "silhouette":
            ax.set_ylim(-1.0, 1.0)
    for j in range(len(metrics_cfg), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Instrument Embedding Separation — Metrics Overview", fontsize=14, y=1.02)
    return fig, axes