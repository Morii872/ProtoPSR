import os
import random
from typing import Optional

import anndata
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
import torch
from scipy.sparse import coo_matrix
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from torch.backends import cudnn

'''
---------------------
author: Yahui Long https://github.com/JinmiaoChenLab/SpatialGlue
e-mail: chen_jinmiao@bii.a-star.edu.sg
AGPL-3.0 LICENSE
---------------------
'''


def construct_neighbor_graph(*adatas, datatype='SPOTS', n_neighbors=3, Arg=None):
    """
    Construct neighbor graphs, including feature graph and spatial graph.
    Feature graph is based expression data while spatial graph is based on cell/spot spatial coordinates.
    """
    if len(adatas) not in (2, 3):
        raise ValueError(f"Expected 2 or 3 AnnData objects, got {len(adatas)}.")

    if len(adatas) == 2 and datatype in ['Stereo-CITE-seq', 'Spatial-epigenome-transcriptome']:
        n_neighbors = 6

    for adata in adatas:
        cell_position = adata.obsm['spatial']
        adata.uns['adj_spatial'] = construct_graph_by_coordinate(
            cell_position,
            n_neighbors=n_neighbors,
        )

    feature_graphs = construct_graph_by_feature(
        *adatas,
        k=getattr(Arg, 'KNN_k', 20),
    )
    for adata, feature_graph in zip(adatas, feature_graphs):
        adata.obsm['adj_feature'] = feature_graph

    return {f'adata_omics{idx}': adata for idx, adata in enumerate(adatas, start=1)}


def pca(adata, use_reps=None, n_comps=10):
    """Dimension reduction with PCA algorithm"""

    from scipy.sparse.csc import csc_matrix
    from scipy.sparse.csr import csr_matrix
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_comps)

    if use_reps is not None:
        feat_pca = pca.fit_transform(adata.obsm[use_reps])
    else:
        if isinstance(adata.X, csc_matrix) or isinstance(adata.X, csr_matrix):
            feat_pca = pca.fit_transform(adata.X.toarray())
        else:
            feat_pca = pca.fit_transform(adata.X)

    return feat_pca


def clr_normalize_each_cell(adata, inplace=True):
    """Normalize count vector for each cell, i.e. for each row of .X"""

    def seurat_clr(x):
        # TODO: support sparseness
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    if not inplace:
        adata = adata.copy()

    adata.X = np.apply_along_axis(
        seurat_clr,
        1,
        (adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X)),
    )
    return adata


def construct_graph_by_feature(
    *adatas,
    k=20,
    mode=None,
    metric="correlation",
    include_self=False,
):
    """Constructing feature neighbor graph according to expresss profiles"""
    if len(adatas) == 0:
        raise ValueError("Expected at least one AnnData object.")

    if mode is None:
        mode = "connectivity" if len(adatas) == 3 else "distance"

    return tuple(
        kneighbors_graph(
            adata.obsm['feat'],
            k,
            mode=mode,
            metric=metric,
            include_self=include_self,
        )
        for adata in adatas
    )


def construct_graph_by_coordinate(cell_position, n_neighbors=3):
    """Constructing spatial neighbor graph according to spatial coordinates."""

    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(cell_position)
    _, indices = nbrs.kneighbors(cell_position)
    x = indices[:, 0].repeat(n_neighbors)
    y = indices[:, 1:].flatten()
    adj = pd.DataFrame(columns=['x', 'y', 'value'])
    adj['x'] = x
    adj['y'] = y
    adj['value'] = np.ones(x.size)
    return adj


def transform_adjacent_matrix(adjacent):
    n_spot = adjacent['x'].max() + 1
    adj = coo_matrix((adjacent['value'], (adjacent['x'], adjacent['y'])), shape=(n_spot, n_spot))
    return adj


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""

    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def preprocess_graph(adj):
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_mx_to_torch_sparse_tensor(adj_normalized)


def adjacent_matrix_preprocessing(*adatas):
    """Converting dense adjacent matrix to sparse adjacent matrix"""
    if len(adatas) not in (2, 3):
        raise ValueError(f"Expected 2 or 3 AnnData objects, got {len(adatas)}.")

    adj = {}

    for idx, adata in enumerate(adatas, start=1):
        adj_spatial = transform_adjacent_matrix(adata.uns['adj_spatial'])
        adj_spatial = adj_spatial.toarray()
        adj_spatial = adj_spatial + adj_spatial.T
        adj_spatial = np.where(adj_spatial > 1, 1, adj_spatial)
        adj[f'adj_spatial_omics{idx}'] = preprocess_graph(adj_spatial)

    for idx, adata in enumerate(adatas, start=1):
        adj_feature = torch.FloatTensor(adata.obsm['adj_feature'].copy().toarray())
        adj_feature = adj_feature + adj_feature.T
        adj_feature = np.where(adj_feature > 1, 1, adj_feature)
        adj[f'adj_feature_omics{idx}'] = preprocess_graph(adj_feature)

    return adj


def lsi(
    adata: anndata.AnnData,
    n_components: int = 20,
    use_highly_variable: Optional[bool] = None,
    **kwargs
) -> None:
    r"""
    LSI analysis (following the Seurat v3 approach)
    """
    if use_highly_variable is None:
        use_highly_variable = "highly_variable" in adata.var
    adata_use = adata[:, adata.var["highly_variable"]] if use_highly_variable else adata
    X = tfidf(adata_use.X)
    X_norm = sklearn.preprocessing.Normalizer(norm="l1").fit_transform(X)
    X_norm = np.log1p(X_norm * 1e4)
    X_lsi = sklearn.utils.extmath.randomized_svd(X_norm, n_components, **kwargs)[0]
    X_lsi -= X_lsi.mean(axis=1, keepdims=True)
    X_lsi /= X_lsi.std(axis=1, ddof=1, keepdims=True)
    adata.obsm["X_lsi"] = X_lsi[:, 1:]


def tfidf(X):
    r"""
    TF-IDF normalization (following the Seurat v3 approach)
    """
    idf = X.shape[0] / X.sum(axis=0)
    if scipy.sparse.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return tf.multiply(idf)
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf


def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
