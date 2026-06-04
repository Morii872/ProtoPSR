import argparse
from sklearn.metrics import normalized_mutual_info_score, mutual_info_score, adjusted_mutual_info_score
from sklearn.metrics import v_measure_score, homogeneity_score, completeness_score
from sklearn.metrics import adjusted_rand_score, fowlkes_mallows_score
from sklearn.metrics.cluster import pair_confusion_matrix
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import json
from datetime import datetime
from pathlib import Path
import numpy as np


def _pair_confusion_counts(pred, true):
    tn, fp, fn, tp = pair_confusion_matrix(true, pred).ravel()
    return float(tp), float(tn), float(fp), float(fn)


def jaccard(pred, true):
    tp, _, fp, fn = _pair_confusion_counts(pred, true)
    denom = tp + fp + fn
    return tp / denom if denom > 0 else 0.0


def F_measure(pred, true, beta=1.0):
    tp, _, fp, fn = _pair_confusion_counts(pred, true)
    prec_denom = tp + fp
    rec_denom = tp + fn
    prec = tp / prec_denom if prec_denom > 0 else 0.0
    rec = tp / rec_denom if rec_denom > 0 else 0.0
    b2 = float(beta) * float(beta)
    denom = b2 * prec + rec
    return (b2 + 1.0) * prec * rec / denom if denom > 0 else 0.0


def read_list_from_file(path):
    list = []
    with open(path, 'r') as f:
        for line in f:
            num = int(line.strip())
            list.append(num)

    return list

def _load_eval_bundle(our_path: str):
    base = Path(our_path).with_suffix('')
    candidates = [
        base.parent / f"{base.name}_eval.npz",
        base.with_suffix(".npz"),
    ]
    for p in candidates:
        if p.exists():
            return np.load(p, allow_pickle=True), p
    return None, None


def _safe_silhouette(embedding: np.ndarray, labels: np.ndarray):
    try:
        if embedding is None or labels is None:
            return None
        if embedding.shape[0] != labels.shape[0]:
            return None
        if np.unique(labels).size < 2:
            return None
        return float(silhouette_score(embedding, labels))
    except Exception:
        return None


def _safe_dbi(embedding: np.ndarray, labels: np.ndarray):
    try:
        if embedding is None or labels is None:
            return None
        if embedding.shape[0] != labels.shape[0]:
            return None
        if np.unique(labels).size < 2:
            return None
        return float(davies_bouldin_score(embedding, labels))
    except Exception:
        return None


def _safe_chi(embedding: np.ndarray, labels: np.ndarray):
    try:
        if embedding is None or labels is None:
            return None
        if embedding.shape[0] != labels.shape[0]:
            return None
        if np.unique(labels).size < 2:
            return None
        return float(calinski_harabasz_score(embedding, labels))
    except Exception:
        return None


def _safe_slisi(spatial: np.ndarray, labels: np.ndarray, k0: int = 30):
    """
    Spatial LISI (sLISI): compute LISI on spatial kNN graph w.r.t. cluster labels,
    then scale to [0, 1] where higher is better (more spatially coherent).
    """
    try:
        if spatial is None or labels is None:
            return None
        if spatial.shape[0] != labels.shape[0]:
            return None
        if np.unique(labels).size < 2:
            return None

        from sklearn.neighbors import NearestNeighbors

        spatial = np.asarray(spatial, dtype=np.float32)
        labels = np.asarray(labels).astype(int)

        n = labels.shape[0]
        k0 = int(max(2, min(k0, n)))
        nn = NearestNeighbors(n_neighbors=k0, metric="euclidean").fit(spatial)
        idx = nn.kneighbors(return_distance=False)  # (n, k0), includes self

        lisi = np.empty(n, dtype=np.float64)
        for i in range(n):
            neigh = labels[idx[i]]
            _, counts = np.unique(neigh, return_counts=True)
            p = counts / counts.sum()
            simpson = np.sum(p * p)
            lisi[i] = 1.0 / simpson if simpson > 0 else np.nan

        median_lisi = float(np.nanmedian(lisi))
        nlabs = int(np.unique(labels).size)
        if nlabs <= 1:
            return None
        return (nlabs - median_lisi) / (nlabs - 1.0)
    except Exception:
        return None


def _plot_similarity_heatmap(
    embedding: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    max_points: int = 1000,
    seed: int = 0,
):
    if embedding is None or labels is None:
        return
    if embedding.shape[0] != labels.shape[0]:
        return

    import matplotlib.pyplot as plt

    n = embedding.shape[0]
    rng = np.random.default_rng(seed)
    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
        embedding = embedding[idx]
        labels = labels[idx]

    order = np.argsort(labels, kind="stable")
    embedding = embedding[order]
    labels = labels[order]

    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    emb = embedding / norm
    sim = emb @ emb.T
    sim = (sim + 1.0) / 2.0

    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5))
    im = ax.imshow(sim, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title("Pairwise similarity (sorted by clusters)")
    ax.set_xlabel("Spots")
    ax.set_ylabel("Spots")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    boundaries = np.where(np.diff(labels) != 0)[0] + 1
    for b in boundaries:
        ax.axhline(b - 0.5, color="white", linewidth=0.3, alpha=0.8)
        ax.axvline(b - 0.5, color="white", linewidth=0.3, alpha=0.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_psr_before_after_similarity_heatmap(
    embedding_before: np.ndarray,
    embedding_after: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    max_points: int = 1000,
    seed: int = 0,
):
    """
    Mechanism plot for PSR: compare pairwise similarities before vs. after PSR is activated,
    using the same ordering (sorted by final cluster labels).
    """
    if embedding_before is None or embedding_after is None or labels is None:
        return
    if embedding_before.shape[0] != labels.shape[0] or embedding_after.shape[0] != labels.shape[0]:
        return

    import matplotlib.pyplot as plt

    n = labels.shape[0]
    rng = np.random.default_rng(seed)
    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
        embedding_before = embedding_before[idx]
        embedding_after = embedding_after[idx]
        labels = labels[idx]

    order = np.argsort(labels, kind="stable")
    embedding_before = embedding_before[order]
    embedding_after = embedding_after[order]
    labels = labels[order]

    def _cos_sim(x: np.ndarray):
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        x = x / norm
        sim = x @ x.T
        return (sim + 1.0) / 2.0

    sim_before = _cos_sim(np.asarray(embedding_before, dtype=np.float32))
    sim_after = _cos_sim(np.asarray(embedding_after, dtype=np.float32))

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    im0 = ax[0].imshow(sim_before, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax[0].set_title("Before PSR: pairwise similarity")
    ax[0].set_xlabel("Spots")
    ax[0].set_ylabel("Spots")

    im1 = ax[1].imshow(sim_after, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax[1].set_title("After PSR: pairwise similarity")
    ax[1].set_xlabel("Spots")
    ax[1].set_ylabel("Spots")

    boundaries = np.where(np.diff(labels) != 0)[0] + 1
    for b in boundaries:
        for a in ax:
            a.axhline(b - 0.5, color="white", linewidth=0.3, alpha=0.8)
            a.axvline(b - 0.5, color="white", linewidth=0.3, alpha=0.8)

    # NOTE: Avoid `tight_layout()` here; it often overlaps the colorbar with the right panel.
    # Manually reserve space for a shared colorbar.
    fig.subplots_adjust(wspace=0.25, right=0.88)
    cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
    fig.colorbar(im1, cax=cax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_pseudo_label_stability(eval_bundle, out_path: Path):
    try:
        epoch = eval_bundle.get("stability_epoch")
        nmi = eval_bundle.get("stability_NMI")
        ari = eval_bundle.get("stability_ARI")
        if epoch is None or nmi is None or ari is None:
            return
        epoch = np.asarray(epoch).astype(int)
        nmi = np.asarray(nmi).astype(float)
        ari = np.asarray(ari).astype(float)
        if epoch.size == 0:
            return

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(6, 3))
        ax.plot(epoch, nmi, label="NMI (t vs t-1)")
        ax.plot(epoch, ari, label="ARI (t vs t-1)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Stability")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Pseudo-label stability during training")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
    except Exception:
        return


def _plot_cluster_proportions(labels_pred: np.ndarray, out_path: Path):
    if labels_pred is None:
        return
    labels_pred = np.asarray(labels_pred).astype(int)
    uniq, cnt = np.unique(labels_pred, return_counts=True)
    order = np.argsort(cnt)[::-1]
    uniq = uniq[order]
    cnt = cnt[order]
    frac = cnt / cnt.sum()

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    ax.bar(np.arange(len(uniq)), frac)
    ax.set_xticks(np.arange(len(uniq)))
    ax.set_xticklabels([str(u) for u in uniq], rotation=90)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Cluster")
    ax.set_title("Cluster size distribution")
    ax.grid(True, axis="y", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_spatial_domain_map(spatial: np.ndarray, labels: np.ndarray, out_path: Path):
    if spatial is None or labels is None:
        return
    spatial = np.asarray(spatial)
    labels = np.asarray(labels).astype(int)
    if spatial.shape[0] != labels.shape[0] or spatial.shape[1] < 2:
        return

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(4, 3.5))
    sca = ax.scatter(spatial[:, 0], spatial[:, 1], c=labels, s=10, cmap="tab20", linewidths=0)
    ax.set_title("Spatial domain map")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_umap_tsne(
    embedding: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    n_neighbors: int = 30,
    tsne_max_points: int = 5000,
    seed: int = 0,
):
    if embedding is None or labels is None:
        return
    if embedding.shape[0] != labels.shape[0]:
        return

    import scanpy as sc
    import anndata as ad
    import matplotlib.pyplot as plt

    emb = np.asarray(embedding, dtype=np.float32)
    lab = np.asarray(labels).astype(str)

    adata = ad.AnnData(X=np.zeros((emb.shape[0], 1), dtype=np.float32))
    adata.obsm["X_emb"] = emb
    adata.obs["cluster"] = lab

    sc.pp.neighbors(adata, use_rep="X_emb", n_neighbors=int(n_neighbors))
    sc.tl.umap(adata)

    sc_val = _safe_silhouette(emb, np.asarray(labels).astype(int))
    umap_title = "UMAP" if sc_val is None else f"UMAP (SC={sc_val:.3f})"

    # t-SNE can be slow for large N; subsample for visualization if needed.
    if adata.n_obs > tsne_max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(adata.n_obs, size=int(tsne_max_points), replace=False)
        adata_tsne = adata[idx].copy()
        sc.tl.tsne(adata_tsne, use_rep="X_emb", random_state=seed)
    else:
        adata_tsne = adata
        sc.tl.tsne(adata_tsne, use_rep="X_emb", random_state=seed)

    fig, ax_list = plt.subplots(1, 2, figsize=(7, 3))
    sc.pl.umap(adata, color="cluster", ax=ax_list[0], title=umap_title, show=False, s=12)
    sc.pl.tsne(adata_tsne, color="cluster", ax=ax_list[1], title="t-SNE", show=False, s=12)
    fig.tight_layout(w_pad=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(arg):
    GT_list = read_list_from_file(args.GT_path)
    # SG_list = read_list_from_file(args.SpatialGlue_path)
    Our_list = read_list_from_file(args.our_path)

    # Our_list = [x+1 for x in Our_list]

    # label_mapping1 = {k: real for k, real in zip(range(0, len(set(GT_list))), set(GT_list))}
    # Our_list = [label_mapping1[label] for label in Our_list]

    print(min(GT_list), max(GT_list))
    print(min(Our_list), max(Our_list))
    print(set(GT_list))
    print(len(GT_list))
    print(len(Our_list))

    Our_Jaccard = jaccard(Our_list, GT_list)
    print(f"our         jaccard: {Our_Jaccard:.6f}")


    Our_F_measure = F_measure(Our_list, GT_list)
    print(f"our         F_measure: {Our_F_measure:.6f}")


    Our_mutual_info = mutual_info_score(GT_list, Our_list)
    print(f"our         Mutual Information: {Our_mutual_info:.6f}")

    Our_nmi = normalized_mutual_info_score(GT_list, Our_list)
    print(f"Our         (NMI): {Our_nmi:.6f}")

    Our_ami = adjusted_mutual_info_score(GT_list, Our_list)
    print(f"Our         (AMI): {Our_ami:.6f}")

    Our_V = v_measure_score(GT_list, Our_list)
    print(f"Our         V-measure: {Our_V:.6f}")

    Our_homogeneity = homogeneity_score(GT_list, Our_list)
    Our_completeness = completeness_score(GT_list, Our_list)
    print(f"Our         Homogeneity: {Our_homogeneity:.6f} Completeness: {Our_completeness:.6f}")

    Our_ari = adjusted_rand_score(GT_list, Our_list)
    print(f"Our         (ARI): {Our_ari:.6f}")

    Our_fmi = fowlkes_mallows_score(GT_list, Our_list)
    print(f"Our         (FMI): {Our_fmi:.6f}")

    # Unsupervised/internal metrics (require eval bundle saved by `main.py`)
    eval_bundle, eval_path = _load_eval_bundle(arg.our_path)
    Our_sc = None
    Our_dbi = None
    Our_chi = None
    Our_slisi = None
    if eval_bundle is not None:
        embedding = eval_bundle.get("embedding")
        labels = eval_bundle.get("labels")
        spatial = eval_bundle.get("spatial")

        if labels is None or np.asarray(labels).shape[0] != len(Our_list):
            labels = np.asarray(Our_list, dtype=np.int64)
        else:
            labels = np.asarray(labels, dtype=np.int64)

        embedding = None if embedding is None else np.asarray(embedding)
        spatial = None if spatial is None else np.asarray(spatial)

        Our_sc = _safe_silhouette(embedding, labels)
        Our_dbi = _safe_dbi(embedding, labels)
        Our_chi = _safe_chi(embedding, labels)
        Our_slisi = _safe_slisi(spatial, labels, k0=getattr(arg, "slisi_k", 30))

        if Our_sc is not None:
            print(f"Our         (SC): {Our_sc:.6f}")
        if Our_dbi is not None:
            print(f"Our         (DBI): {Our_dbi:.6f}")
        if Our_chi is not None:
            print(f"Our         (CHI): {Our_chi:.6f}")
        if Our_slisi is not None:
            print(f"Our         (sLISI): {Our_slisi:.6f}")
        print(f"Loaded eval bundle: {eval_path}")

        if not getattr(arg, "no_plots", False):
            base = Path(arg.our_path).with_suffix('')
            _plot_similarity_heatmap(embedding, labels, base.parent / f"{base.name}_sim_heatmap.png",
                                     max_points=getattr(arg, "max_heatmap_points", 1000))
            _plot_pseudo_label_stability(eval_bundle, base.parent / f"{base.name}_pseudo_stability.png")
            _plot_cluster_proportions(labels, base.parent / f"{base.name}_cluster_proportions.png")
            _plot_umap_tsne(embedding, labels, base.parent / f"{base.name}_umap_tsne.png",
                            n_neighbors=getattr(arg, "umap_neighbors", 30),
                            tsne_max_points=getattr(arg, "tsne_max_points", 5000))
            _plot_spatial_domain_map(spatial, labels, base.parent / f"{base.name}_spatial_domain.png")

            emb_pre_psr = eval_bundle.get("embedding_pre_psr")
            if emb_pre_psr is not None:
                _plot_psr_before_after_similarity_heatmap(
                    np.asarray(emb_pre_psr),
                    embedding,
                    labels,
                    base.parent / f"{base.name}_psr_consistency.png",
                    max_points=getattr(arg, "max_heatmap_points", 1000),
                )

    timestamp = datetime.now().isoformat()
    dataset_name = Path(arg.GT_path).stem  # infer dataset from GT file name

    metrics = {
        "Jaccard": Our_Jaccard,
        "F_measure": Our_F_measure,
        "Mutual_Information": Our_mutual_info,
        "NMI": Our_nmi,
        "AMI": Our_ami,
        "V_measure": Our_V,
        "Homogeneity": Our_homogeneity,
        "Completeness": Our_completeness,
        "ARI": Our_ari,
        "FMI": Our_fmi,
        "SC": Our_sc,
        "DBI": Our_dbi,
        "CHI": Our_chi,
        "sLISI": Our_slisi,
    }

    # save metrics to text file (overwrite, original behavior)
    with open(arg.save_path, 'w', encoding='utf-8') as f:
        f.write(f"Our     jaccard: {Our_Jaccard:.6f}\n")
        f.write(f"Our     F_measure: {Our_F_measure:.6f}\n")
        f.write(f"Our     Mutual Information: {Our_mutual_info:.6f}\n")
        f.write(f"Our     NMI: {Our_nmi:.6f}\n")
        f.write(f"Our     AMI: {Our_ami:.6f}\n")
        f.write(f"Our     V-measure: {Our_V:.6f}\n")
        f.write(f"Our     Homogeneity: {Our_homogeneity:.6f}\n")
        f.write(f"Our     Completeness: {Our_completeness:.6f}\n")
        f.write(f"Our     (ARI): {Our_ari:.6f}\n")
        f.write(f"Our     (FMI): {Our_fmi:.6f}\n")
        if Our_sc is not None:
            f.write(f"Our     (SC): {Our_sc:.6f}\n")
        if Our_dbi is not None:
            f.write(f"Our     (DBI): {Our_dbi:.6f}\n")
        if Our_chi is not None:
            f.write(f"Our     (CHI): {Our_chi:.6f}\n")
        if Our_slisi is not None:
            f.write(f"Our     (sLISI): {Our_slisi:.6f}\n")

    # append args + metrics to a JSONL log if enabled
    if arg.log_path:
        log_path = Path(arg.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": timestamp,
            "dataset": dataset_name,
            "args": vars(arg).copy(),
            "metrics": metrics,
        }
        record["args"].pop("log_path", None)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(record, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to modify global variable')
    parser.add_argument('--GT_path', default='./HLN/GT_labels.txt', type=str, help='GT_path')
    parser.add_argument('--our_path', default='./results/HLN.txt', type=str, help='our_path')
    parser.add_argument('--save_path', default='./results/HLN_metrics.txt', type=str, help='our_path')
    parser.add_argument('--slisi_k', type=int, default=30, help='kNN size for spatial LISI (sLISI)')
    parser.add_argument('--no_plots', action='store_true', help='Disable extra plots (heatmap/stability/tsne/etc.)')
    parser.add_argument('--max_heatmap_points', type=int, default=1000, help='Max points for similarity heatmap')
    parser.add_argument('--umap_neighbors', type=int, default=30, help='kNN size for UMAP neighbors')
    parser.add_argument('--tsne_max_points', type=int, default=5000, help='Max points for t-SNE visualization')
    parser.add_argument('--log_path', default='./results/metrics_run_log.jsonl', type=str,
                        help='Append args + metrics here (JSONL). Leave empty to disable logging.')

    args = parser.parse_args()
    main(args)
