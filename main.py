import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import torch
import pandas as pd
import scanpy as sc
import numpy as np
import argparse
import time
from pathlib import Path
from ProtoPSR.preprocess import fix_seed
from ProtoPSR.preprocess import clr_normalize_each_cell, construct_neighbor_graph, lsi, pca
from ProtoPSR.Train_model import Train, Train_3M
from ProtoPSR.utils import clustering

def main(args):
    # define device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # read data
    if args.data_type in ['10x', 'SPOTS', 'Stereo-CITE-seq']:
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ADT.h5ad')
    elif args.data_type == 'Spatial-epigenome-transcriptome':
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_peaks_normalized.h5ad')
    elif args.data_type == 'Simulation':
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ADT.h5ad')
        adata_omics3 = sc.read_h5ad(args.file_fold + 'adata_ATAC.h5ad')

    adata_omics1.var_names_make_unique()
    adata_omics2.var_names_make_unique()
    if args.data_type == 'Simulation':
        adata_omics3.var_names_make_unique()

        # Fix random seed

    random_seed = 2024
    fix_seed(random_seed)

    # Preprocess
    if args.data_type == '10x':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Spatial-epigenome-transcriptome':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.filter_cells(adata_omics1, min_genes=200)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=50)
        # ATAC
        adata_omics2 = adata_omics2[
            adata_omics1.obs_names].copy()  # .obsm['X_lsi'] represents the dimension reduced feature
        if 'X_lsi' not in adata_omics2.obsm.keys():
            sc.pp.highly_variable_genes(adata_omics2, flavor="seurat_v3", n_top_genes=3000)
            lsi(adata_omics2, use_highly_variable=False, n_components=51)
        adata_omics2.obsm['feat'] = adata_omics2.obsm['X_lsi'].copy()
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'SPOTS':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Stereo-CITE-seq':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.filter_cells(adata_omics1, min_genes=80)
        sc.pp.filter_genes(adata_omics2, min_cells=50)
        adata_omics2 = adata_omics2[adata_omics1.obs_names].copy()
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Simulation':
        n_protein = adata_omics2.n_vars
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=n_protein)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=n_protein)
        # ATAC
        sc.pp.highly_variable_genes(adata_omics3, flavor="seurat_v3", n_top_genes=3000)
        lsi(adata_omics3, use_highly_variable=False, n_components=n_protein + 1)
        adata_omics3.obsm['feat'] = adata_omics3.obsm['X_lsi'].copy()

        data = construct_neighbor_graph(adata_omics1, adata_omics2, adata_omics3)
    else:
        assert 0

    # define model
    if args.data_type == 'Simulation':
        model = Train_3M(data, datatype=args.data_type, device=device, Arg=args)
    else:
        model = Train(data, datatype=args.data_type, device=device, Arg=args)

    start_time = time.time()

    # train model
    output = model.train()

    end_time = time.time()

    print("Training time: ", end_time - start_time)
    # torch.save(model.model.state_dict(), 'model_weights/ProtoPSR_' + args.data_type + '.pth')

    adata = adata_omics1.copy()
    adata.obsm['emb_latent_omics1'] = output['emb_latent_omics1'].copy()
    adata.obsm['emb_latent_omics2'] = output['emb_latent_omics2'].copy()
    adata.obsm['ProtoPSR'] = output['ProtoPSR'].copy()

    # Clustering
    tool = 'mclust' # mclust, leiden, and louvain
    clustering(adata, key='ProtoPSR', add_key='ProtoPSR', n_clusters=args.n_clusters, method=tool, use_pca=True)

    label = adata.obs['ProtoPSR']

    if args.data_type == 'Simulation':
        ids = label.index.astype(str).str[:4]
        int_list = [int(num_str) for num_str in ids]
        list = [-1 for i in range(len(int_list))]
        for i in range(len(int_list)):
            list[int_list[i]] = label[i]
        spot_size = 60
    else:
        list = label.tolist()
        spot_size = 20

    # Save results
    output_file = args.txt_out_path
    with open(output_file, 'w') as f:
        for num in list:
            f.write(f"{num}\n")

    # visualization

    if args.data_type == 'Stereo-CITE-seq':
        adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]
    elif args.data_type == 'SPOTS':
        # flip tissue image
        adata.obsm['spatial'] = np.rot90(np.rot90(np.rot90(np.array(adata.obsm['spatial'])).T).T).T
        adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]

    # Save an evaluation bundle for downstream metrics/plots (embedding + labels + spatial + training stability).
    out_base = Path(args.txt_out_path).with_suffix('')
    eval_path = out_base.parent / f"{out_base.name}_eval.npz"
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    emb = np.asarray(adata.obsm['ProtoPSR'])
    spatial = np.asarray(adata.obsm['spatial']) if 'spatial' in adata.obsm else None
    labels = np.asarray(list, dtype=np.int64)
    pre_emb = output.get("ProtoPSR_pre_psr")
    pre_epoch = output.get("pre_psr_epoch")

    if args.data_type == 'Simulation':
        emb_reordered = np.zeros((labels.shape[0], emb.shape[1]), dtype=emb.dtype)
        spatial_reordered = None if spatial is None else np.zeros((labels.shape[0], spatial.shape[1]), dtype=spatial.dtype)
        for i, idx in enumerate(int_list):
            emb_reordered[idx] = emb[i]
            if spatial_reordered is not None:
                spatial_reordered[idx] = spatial[i]
        emb = emb_reordered
        spatial = spatial_reordered
        if pre_emb is not None:
            pre_emb = np.asarray(pre_emb)
            pre_emb_reordered = np.zeros((labels.shape[0], pre_emb.shape[1]), dtype=pre_emb.dtype)
            for i, idx in enumerate(int_list):
                pre_emb_reordered[idx] = pre_emb[i]
            pre_emb = pre_emb_reordered

    payload = {
        "embedding": emb,
        "labels": labels,
    }
    if spatial is not None:
        payload["spatial"] = spatial
    if pre_emb is not None:
        payload["embedding_pre_psr"] = np.asarray(pre_emb)
        if pre_epoch is not None:
            payload["embedding_pre_psr_epoch"] = np.int64(pre_epoch)

    stability = output.get("pseudo_stability") or []
    if stability:
        payload["stability_epoch"] = np.asarray([d.get("epoch", -1) for d in stability], dtype=np.int64)
        payload["stability_NMI"] = np.asarray([d.get("NMI", np.nan) for d in stability], dtype=np.float64)
        payload["stability_ARI"] = np.asarray([d.get("ARI", np.nan) for d in stability], dtype=np.float64)
        payload["stability_changed_ratio"] = np.asarray([d.get("changed_ratio", np.nan) for d in stability], dtype=np.float64)
        payload["stability_K"] = np.asarray([d.get("K", -1) for d in stability], dtype=np.int64)

    np.savez(eval_path, **payload)
    print(f"Saved eval bundle: {eval_path}")

    import matplotlib.pyplot as plt
    fig, ax_list = plt.subplots(1, 2, figsize=(7, 3))
    sc.pp.neighbors(adata, use_rep='ProtoPSR', n_neighbors=500)
    sc.tl.umap(adata)

    sc.pl.umap(adata, color='ProtoPSR', ax=ax_list[0], title='ProtoPSR', s=spot_size, show=False)
    sc.pl.embedding(adata, basis='spatial', color='ProtoPSR', ax=ax_list[1], title='ProtoPSR', s=spot_size, show=False)

    plt.tight_layout(w_pad=0.3)
    plt.savefig(args.vis_out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to modify global variable')
    parser.add_argument('--file_fold', type=str,
                        help='Path to data folder')
    parser.add_argument('--data_type', type=str,
                        choices=['10x', 'Spatial-epigenome-transcriptome', 'SPOTS', 'Stereo-CITE-seq', 'Simulation'],
                        help='data_type')
    parser.add_argument('--n_clusters', type=int,
                        help='n_clusters for clustering')

    parser.add_argument('--init_k', type=int, default=10, help='init k')
    parser.add_argument('--KNN_k', type=int, default=20, help='KNN_k')
    parser.add_argument('--alpha', type=float, default=0.9, help='init k')
    parser.add_argument('--cl_weight', type=float, default=1, help='weight')
    parser.add_argument('--RNA_weight', type=float, default=5, help='weight')
    parser.add_argument('--ADT_weight', type=float, default=5, help='weight')
    parser.add_argument('--tau', type=float, default=2, help='temperature')
    parser.add_argument('--tau_min', type=float, default=1.0, help='min temperature for annealing in CL/InfoNCE')
    parser.add_argument('--margin', type=float, default=0.0, help='margin on positive logit in CL (InfoNCE)')
    parser.add_argument('--centroid_ema', type=float, default=0.9, help='EMA momentum for centroids (stability)')
    parser.add_argument('--lambda_psr', type=float, default=0.0, help='weight for PSR loss')
    parser.add_argument('--psr_warmup', type=int, default=100, help='epochs to warm up before enabling PSR loss')
    parser.add_argument('--vis_out_path', type=str, default='results/HLN.png', help='vis_out_path')
    parser.add_argument('--txt_out_path', type=str, default='results/HLN.txt', help='txt_out_path')
    args = parser.parse_args()
    main(args)
