# scCAPP

**scCAPP** predicts surface protein signals and paired marker states from restricted single-cell RNA panels. It learns from paired RNA and antibody-derived tag (ADT) measurements. Prediction requires only RNA counts for the genes in the fitted panel.

## Method Summary

A cell-wide encoder summarizes the observed gene proportions. A reference profile estimated from training donors stabilizes this representation when RNA counts are low. In parallel, each antibody has a learned query that attends to individual genes. The cell-wide and protein-specific outputs add together to predict the centered log-ratio (CLR) signal for each antibody.

A second head estimates the joint high and low states of two markers within a specified cell population. It combines two sets of marker probabilities using cell-specific mixture weights. Gaussian mixtures fitted to measured training signals define the state labels.

## Repository Layout

```text
src/sccapp/              Model, preprocessing, training and evaluation
scripts/run_sccapp.py    Experiment runner
dataset/                 Download instructions and local data
configs/                 Gene panels, antibody channels and donor splits
examples/                Quick check, custom data and prediction examples
tests/                   Model, alignment and evaluation tests
```

## Installation

The reference environment uses Python 3.10 and PyTorch 2.10. Clone the repository and install scCAPP in a virtual environment.

```bash
git clone https://github.com/sesh081421/scCAPP.git
cd scCAPP

python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

The runner selects a CUDA device with bfloat16 support when available. For a three-epoch CPU check with simulated cells, run `bash examples/run_quick_check.sh`.

## Data

Follow the [dataset download instructions](dataset/README.md) and place `datasets.zip` in the repository root. Extract it once.

```bash
python -m zipfile -e datasets.zip .
```

Each file contains one dataset with separate training, validation and test donors. The two Immune Aging tissues are evaluated separately.

| File | Tissue | Training cells | Validation cells | Test cells | Antibodies |
|---|---|---:|---:|---:|---:|
| `li_day0.npz` | Blood | 27,423 | 14,223 | 11,718 | 224 |
| `neurips2021.npz` | Bone marrow | 60,069 | 17,141 | 13,051 | 134 |
| `immuneaging2025_blood.npz` | Blood | 67,040 | 17,485 | 25,929 | 127 |
| `immuneaging2025_bone_marrow.npz` | Bone marrow | 104,640 | 19,058 | 18,071 | 127 |
| `pediatric_bm2026.npz` | Bone marrow | 45,030 | 22,021 | 23,659 | 138 |

See [data sources and panel definitions](configs/README.md) for the source records, preprocessing and marker pairs.

## Run scCAPP

Try the Li dataset with 100 genes and one seed.

```bash
python scripts/run_sccapp.py \
  --dataset-file dataset/li_day0.npz \
  --panel-sizes 100 \
  --seeds 0 \
  --n-epochs 3 \
  --output-root results_sccapp_li
```

Run all five datasets with three panel sizes and five seeds.

```bash
python scripts/run_sccapp.py \
  --data-root dataset \
  --panel-sizes 100 200 500 \
  --seeds 0 1 2 3 4 \
  --output-root results_sccapp \
  --skip-existing
```

Select specific datasets by filename without the `.npz` extension.

```bash
python scripts/run_sccapp.py \
  --data-root dataset \
  --datasets li_day0 neurips2021 \
  --panel-sizes 200 \
  --seeds 0 1 2 3 4 \
  --output-root results_sccapp_subset
```

Repeat a command with `--skip-existing` to reuse complete runs with matching inputs and settings. Use a separate output root when changing the configuration. Add `--deterministic` for repeat runs on the same hardware and software. Use `--device cpu` or `--device cuda` to set the device explicitly.

## Outputs

```text
results_sccapp/
  seed_0/panel_100/scCAPP/li_day0/
    model.pt              Selected checkpoint and training statistics
    history.csv           Training losses and validation scores
    predictions.npz       Per-cell CLR estimates and state probabilities
    donor_metrics.csv     Protein scores by test donor
    pair_metrics.csv      State scores by donor and marker pair
    summary.json          Settings and scores
  seed_scores_long.csv
  dataset_panel_summary.csv
  panel_summary.csv
  overall_summary.csv
```

The [examples](examples/README.md) show how to reuse a checkpoint, inspect predictions and prepare a custom dataset.

## Model and Protocol

- Each model uses the first 100, 200 or 500 genes in the order estimated from training donors.
- The cell-wide encoder has two layers of width 256. Antibody queries attend to 64-dimensional gene tokens with four attention heads.
- The objective combines standardized MSE, within-group MSE weighted by 0.5 and state negative log likelihood weighted by 0.05.
- AdamW uses a learning rate of 0.0005, weight decay of 0.001, dropout of 0.2 and a batch size of 512.
- The selected epoch minimizes validation NMSE + 0.5 × (1 − PCC). Training lasts up to 96 epochs with patience 16.
- The runner loads measured test signals for scoring after saving the predictions. Summary tables report means and sample standard deviations across seeds.

See the [model description](src/sccapp/README.md) for the probability calculation and evaluation details. Run `python -m unittest discover -s tests -v` to check the implementation.

## License

The scCAPP code and documentation are available under the [MIT License](LICENSE). The datasets are distributed separately and retain the terms of their [original sources](configs/README.md#data-sources).
