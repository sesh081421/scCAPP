# Examples

Run the examples from the repository root after installing scCAPP.

## Quick Check

```bash
bash examples/run_quick_check.sh
```

This creates `results_sccapp_quick/data/example.npz` with simulated measurements and runs three CPU epochs. The example uses the same file layout as the benchmark datasets.

## Train on One Dataset

Download [datasets.zip](../dataset/README.md) and extract it at the repository root. To train on the first 100 genes of the Li panel, run the following command.

```bash
python scripts/run_sccapp.py \
  --dataset-file dataset/li_day0.npz \
  --panel-sizes 100 \
  --seeds 0 \
  --n-epochs 3 \
  --output-root results_sccapp_li
```

## Predict from RNA

Use the selected checkpoint to predict signals for the held-out cells in the same study. The prediction command reads only `test_counts`, `genes` and `test_cell_id` from this file.

```bash
python -m sccapp.predict \
  results_sccapp_li/seed_0/panel_100/scCAPP/li_day0/model.pt \
  dataset/li_day0.npz \
  results_sccapp_li/predictions.npz
```

For new cells, replace `dataset/li_day0.npz` with an RNA-only file containing `counts`, `genes` and `cell_id`. All fitted genes must be present. The predictor reorders columns by gene name and preserves cell order.

```python
import numpy as np

with np.load("results_sccapp_li/predictions.npz", allow_pickle=False) as pred:
    print(pred["clr"].shape)
    print(pred["pair_names"], pred["states"])
    print(pred["probability"][0], pred["decision"][0])
    np.testing.assert_allclose(pred["probability"].sum(axis=2), 1.0)
```

See [the CLR readout example](../src/sccapp/README.md#inspect-the-clr-readout) to inspect the learned IgD and CD27 queries.

## Evaluate Saved Models

To reuse the checkpoint above and compute donor and marker metrics, pass the folder that contains the seed directories.

```bash
python scripts/run_sccapp.py \
  --dataset-file dataset/li_day0.npz \
  --panel-sizes 100 \
  --seeds 0 \
  --weights-root results_sccapp_li \
  --output-root results_sccapp_eval
```

## Input Arrays

The benchmark uses one compressed NumPy file per dataset. The fitting rows include both training and validation donors. Separate arrays prefixed with `test_` hold the test cells. The groups share the same gene, protein and marker-pair order.

| Array | Contents |
|---|---|
| `genes`, `proteins` | Unique names in matrix column order |
| `pair_names` | Marker pairs in first/second order |
| `marker_index` | Two zero-based protein indices for each pair |
| `counts`, `clr` | Fitting cells × genes and fitting cells × antibodies |
| `cell_id`, `donor`, `cell_type` | Identifiers and cell annotation for each fitting row |
| `split` | 0 for training and 1 for validation |
| `population` | Boolean membership for each fitting cell and pair |
| `train_thresholds` | Optional training-only boundaries, with two NaNs for each disabled pair |
| `test_counts`, `test_cell_id` | Held-out RNA and row identifiers in prediction order |
| `test_clr`, `test_donor`, `test_population` | Held-out antibody signals, donor codes and population masks for evaluation |

Use Unicode strings for names and nonnegative integer RNA counts. The benchmark stores 500 genes per dataset, ranked on training cells. Each requested panel takes the first 100, 200 or 500 columns. Models and transformations are fitted independently for each panel.

For a custom dataset, keep each donor in a single partition. Use unique cell IDs across partitions. Compute `sccapp.data.clr` across all measured ADT channels before filtering controls. Define marker indices and population masks using the study annotations. Omit `train_thresholds` to estimate boundaries from the training rows. Training requires at least one eligible pair.

The runner can train on the fitting arrays alone. Add `test_counts` and `test_cell_id` for prediction. Include `test_clr` and `test_donor` to score protein signals, then add `test_population` for marker-state evaluation.

## Marker States

Two-component Gaussian mixtures fitted within each training population define one threshold per marker. A value above its threshold is high.

| State | First marker | Second marker |
|---|---|---|
| S1 | Low | Low |
| S2 | High | Low |
| S3 | Low | High |
| S4 | High | High |

Interpret each pair within its specified population. `probability` has shape cells × supported pairs × 4. `argmax` gives the most likely state. `decision` adjusts the call for training frequencies. The reported `macro_f1` scores `decision`. The separate `clr_macro_f1` applies the training thresholds to the predicted CLR signals.
