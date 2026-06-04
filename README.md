# ProtoPSR

ProtoPSR is a prototype-aware graph representation learning pipeline for spatial multi-omics analysis. The code learns a joint spatial representation from two or three omics modalities, performs spatial domain clustering, and saves cluster labels, embeddings, diagnostic arrays, and visualization figures.

The current implementation supports:

- 10x spatial RNA + ADT data
- SPOTS spatial RNA + ADT data
- Stereo-CITE-seq spatial RNA + ADT data
- Spatial epigenome-transcriptome RNA + ATAC data
- Three-modality simulation data with RNA + ADT + ATAC

Part of the code is derived from SpatialGlue.

## Repository Structure

```text
.
|-- main.py                     # Main training, clustering, and visualization entry point
|-- cal_matrics.py              # Metric calculation and diagnostic plotting
|-- clustering_utils.py         # Prototype split-and-merge clustering utilities
|-- metric.py                   # Additional metric implementations
|-- run.sh                      # Example commands for supported datasets
|-- requirements.txt            # Python dependencies
`-- ProtoPSR/
    |-- model.py                # Unified 2M/3M encoder-decoder model
    |-- preprocess.py           # Unified 2M/3M preprocessing and graph construction
    |-- Train_model.py          # 2M and 3M training classes
    |-- optimal_clustering.py   # Prototype contrastive clustering loss
    |-- train_utils.py          # Shared train-time graph parameterization
    `-- utils.py                # Spatial clustering helpers
```

## Installation

Create and activate a Python environment:

```bash
conda create -n protopsr python=3.8
conda activate protopsr
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The default clustering step uses R `mclust` through `rpy2`, so you also need an R installation and the R package `mclust`:

```r
install.packages("mclust")
```

## Data Format

Input files must be stored as `anndata.AnnData` objects in `.h5ad` format. Each modality must contain spatial coordinates in:

```python
adata.obsm["spatial"]
```

The expected files depend on `--data_type`:

| `--data_type` | Required files under `--file_fold` |
| --- | --- |
| `10x` | `adata_RNA.h5ad`, `adata_ADT.h5ad` |
| `SPOTS` | `adata_RNA.h5ad`, `adata_ADT.h5ad` |
| `Stereo-CITE-seq` | `adata_RNA.h5ad`, `adata_ADT.h5ad` |
| `Spatial-epigenome-transcriptome` | `adata_RNA.h5ad`, `adata_peaks_normalized.h5ad` |
| `Simulation` | `adata_RNA.h5ad`, `adata_ADT.h5ad`, `adata_ATAC.h5ad` |

For evaluation with `cal_matrics.py`, provide a ground-truth label file with one label per line.

## Quick Start

Create the output directory first:

```bash
mkdir -p results
```

Run the Human Lymph Node example:

```bash
python main.py \
  --file_fold ./Data/HLN/ \
  --data_type 10x \
  --n_clusters 10 \
  --init_k 10 \
  --KNN_k 20 \
  --RNA_weight 2 \
  --ADT_weight 2 \
  --alpha 0.9 \
  --cl_weight 1 \
  --lambda_psr 2 \
  --psr_warmup 50 \
  --tau 2 \
  --tau_min 1 \
  --margin 0.3 \
  --centroid_ema 0.9 \
  --vis_out_path results/HLN.png \
  --txt_out_path results/HLN.txt
```

Or run the bundled examples:

```bash
sh run.sh
```

## Example Commands

Mouse brain spatial epigenome-transcriptome:

```bash
python main.py \
  --file_fold ./Data/Mouse_Brain/ \
  --data_type Spatial-epigenome-transcriptome \
  --n_clusters 14 \
  --init_k 14 \
  --KNN_k 30 \
  --RNA_weight 1 \
  --ADT_weight 8 \
  --alpha 0.9 \
  --cl_weight 2 \
  --lambda_psr 2 \
  --psr_warmup 50 \
  --tau 2 \
  --tau_min 1.0 \
  --margin 0.3 \
  --centroid_ema 0.9 \
  --vis_out_path results/MB.png \
  --txt_out_path results/MB.txt
```

Three-modality simulation:

```bash
python main.py \
  --file_fold ./Data/Simulation/ \
  --data_type Simulation \
  --n_clusters 5 \
  --init_k 5 \
  --KNN_k 20 \
  --alpha 0.9 \
  --cl_weight 1 \
  --lambda_psr 2 \
  --psr_warmup 50 \
  --tau 2 \
  --tau_min 1.0 \
  --margin 0.3 \
  --centroid_ema 0.9 \
  --vis_out_path results/Simulation.png \
  --txt_out_path results/Simulation.txt
```

## Outputs

Running `main.py` writes:

- Predicted labels: the file specified by `--txt_out_path`
- Visualization figure: the file specified by `--vis_out_path`
- Evaluation bundle: `{txt_out_path_without_suffix}_eval.npz`

The `.npz` bundle may contain:

- `embedding`: learned ProtoPSR embedding
- `labels`: predicted cluster labels
- `spatial`: spatial coordinates, if available
- `embedding_pre_psr`: embedding snapshot before PSR activation, if `--lambda_psr > 0`
- `stability_*`: pseudo-label stability statistics, if available

## Evaluation

After running `main.py`, compute metrics with:

```bash
python cal_matrics.py \
  --GT_path ./Data/HLN/GT_labels.txt \
  --our_path ./results/HLN.txt \
  --save_path ./results/HLN_metrics.txt
```

Example ground-truth paths used by `run.sh`:

- HLN: `./Data/HLN/GT_labels.txt`
- Mouse Brain: `./Data/Mouse_Brain/MB_cluster.txt`
- Simulation: `./Data/Simulation/GT.txt`

## Notes

- The script assumes output directories already exist. Create `results/` or your custom output directory before running.
- Final clustering uses `mclust` by default. If `rpy2`, R, or the R package `mclust` is missing, the training may finish but final clustering will fail.
- The `Simulation` data type uses the three-modality training path. Other supported data types use the two-modality path.
- Input modalities should describe the same spatial locations or be aligned to the same observations before running.

## License and Attribution

Part of this repository is adapted from SpatialGlue and PRAGA:

Long, Y. et al. Deciphering spatial domains from spatial multi-omics with SpatialGlue. *Nature Methods*, 2024.

Huang et al. PRAGA: Prototype-aware Graph Adaptive Aggregation for Spatial Multi-modal Omics Analysis, 2025

Please cite the relevant original works if you use this code or the referenced datasets in your research.
