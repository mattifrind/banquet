# Embedding Comparison: Loads different embedding models, computes embeddings on SynthSOD dataset,
# evaluates clustering quality, and visualizes in 2D using PCA and t-SNE.

# Duplicate of EmbeddingComparison.ipynb as a .py script for easier execution.

DATA_ROOT = "/Volumes/MJFProd/synth-orch-data/data/SynthSOD-embeddings"
import torch
import glob
import matplotlib.pyplot as plt
import os
from models import Passt, TorchVGGish, Clap
from evaluation import compute_separation_metrics, project_and_plot_2d, compute_embeddings, plot_separation_metrics

passt = Passt()
vggish = TorchVGGish()
clap = Clap()

def test_model(model, model_name, recompute=False):
    print(f"Evaluating model: {model_name}")
    if recompute or not os.path.exists(f"cached_embeddings/{model_name}_embeddings.pt"):
        embeddings = {}
        for filepath in glob.glob(f"{DATA_ROOT}/*_train.npz"):
            inst_name = filepath.split("/")[-1].split(".npz")[0].replace("_test", "").replace("_train", "")
            print(f"Processing: {inst_name}")
            emb = compute_embeddings(filepath, model, batch_size=32)
            embeddings[inst_name] = emb
        torch.save(embeddings, f"cached_embeddings/{model_name}_embeddings.pt")
    else:
        embeddings = torch.load(f"cached_embeddings/{model_name}_embeddings.pt")
    results = compute_separation_metrics(embeddings)
    print(f"Metrics for {model_name}:")
    print("Silhouette Score (↑, [-1,1]):\t\t", results['silhouette'])
    print("Davies-Bouldin Score (↓, [0,inf)):\t", results['davies_bouldin'])
    print("Calinski-Harabasz Score (↑):\t\t", results['calinski_harabasz'])
    print("Fisher Ratio (↑, >=0):\t\t\t", results['fisher_ratio'])
    print("Mean Centroid Distance (↑):\t\t", results['mean_centroid_distance'])
    project_and_plot_2d(embeddings, method="pca")
    plt.savefig(f"images/{model_name}_pca.png")
    plt.show()
    project_and_plot_2d(embeddings, method="tsne")
    plt.savefig(f"images/{model_name}_tsne.png")
    plt.show()
    return results

results = {}
results["Passt"] = test_model(passt, "Passt")
results["VGGish"] = test_model(vggish, "TorchVGGish")
results["Clap"] = test_model(clap, "Clap")
plot_separation_metrics(results)
plt.show()


