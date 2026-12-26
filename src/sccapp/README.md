# scCAPP method

## RNA representations

For G genes and P antibody outputs, the per-cell input has G nonnegative integer counts. Let `x` be these counts and `N` their sum. To estimate a reference composition π, normalize each nonempty training cell to unit sum and average the resulting vectors within each donor. Average those donor means with equal weight, omitting donors without any observed molecules. Floor entries at 10⁻¹⁰ and renormalize to unit sum.

For each gene g, compute `100 × sqrt((x[g] + 4π[g]) / (N + 4))`. Before the square root, a nonempty cell contributes a fraction `N / (N + 4)` of its own observed proportions. The remaining mass comes from π. All-zero cells map to the same reference composition. The reference and moments are fitted once on unmodified training counts and stored with the model. Inference uses only the cell being predicted.

Standardize each feature by its training mean and population standard deviation, with a minimum scale of 0.1. Two layers of width 256 each apply a linear map, layer normalization, GELU and dropout. The result is a shared cell vector h used by the abundance and probability heads.

Each RNA token is a learned 64-dimensional gene vector plus a shared vector multiplied by log(1 + count). A masked gene contributes its identity alone. For each of P antibody channels a learned query reads all gene tokens with four attention heads. Residual connections and a 64 → 128 → 64 feed-forward block produce P protein representations of dimension 64. Each query is shared over cells. Its attention output depends on the cell.

## Protein prediction

A linear layer maps h to one value for each antibody. A shared 64 → 64 → 1 network with GELU reads each protein representation. The two P-dimensional outputs are added element by element. The predictor restores the training standard deviation and mean of each antibody channel to return CLR signals.

## Four-state prediction

A linear map from the cell-wide representation produces 2 scores. Softmax makes them nonnegative weights that sum to one. For each marker in a pair, a global linear map and a local linear map contribute to a logit in each component. A sigmoid gives the probability that this marker is high in that component.

For one component, write the high probabilities for the two markers as a and b. In S1–S4 order, the probabilities are (1−a)(1−b), a(1−b), (1−a)b and ab. Take the weighted sum over components. The weights come from the cell, so different marker pairs can share the same latent mixture. The mixture components are latent quantities without predefined cell identities.

The two T-cell pairs share a population. Marginalizing the fitted distribution over other combinations of their four marker channels is exploratory. The training loss alone cannot identify all interactions between two different pairs.

The state probabilities are conditional on the predefined population. Each output refers to the corresponding pair in marker order. CD16 can appear in two different populations with different thresholds. An unsupported pair contributes no training loss and is omitted from the prediction file.

## Training objective

Training starts with the mean squared error of standardized protein levels across cells and antibodies. For each donor and cell type in a minibatch with at least two cells, center the error of each antibody by its group mean. Average the squared centered errors within groups and then equally across groups. Add this term with weight 0.5. Unknown annotations are excluded from this term.

For each applicable pair, add the negative log probability of the measured state. The loss normalizes each pair by its frequency under donor-balanced sampling and averages over the enabled pairs. The multiplier on the resulting state loss is 0.05. Gradients from this term update the RNA encoder and the state output layers.

| Setting | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Weight decay | 0.001 |
| Dropout | 0.2 |
| Batch size | 512 |
| Gradient norm limit | 1 |
| Minimum epochs | 24 |
| Maximum epochs | 96 |
| Patience | 16 |

For the paired architecture evaluation, the training CLI sets paired_init=True. The CPU generator reserves 256 × (G + 258) uniform draws between the expression encoder and the prediction layers so the shared tensors have identical initial values in the paired fits. These draws create no model parameters. Checkpoint inference does not require this initialization setting.

The optimizer draws cells with replacement, giving every training donor equal total mass. Each draw uses a count-retention probability of 1.0, 0.7 or 0.4, selected uniformly. Each gene is masked independently with probability 0.2. Validation and prediction use unmodified panel counts.

At each epoch, validation calculates NMSE using training standard deviations and the mean Pearson correlation across antibody channels. Donors receive equal weight. The selected checkpoint minimizes NMSE + 0.5 × (1 − PCC) with a minimum improvement of 0.00001. The epoch criterion uses only regression performance.

## Reading a state distribution

Each row in `probability` contains the four unmodified state probabilities. `argmax` returns the most likely state. The primary `decision` multiplies each probability by `clip((0.125 / p) ** 1, 1, 3)` and takes the maximum. To estimate p, weight training cells in the population by the inverse square root of their donor's population size, normalize these weights to mean one, add one count per state and normalize.

## Dependence and resolution

Let q denote the four state probabilities and r their product distribution with the same two marginals. Set d = q₄ − r₄. Then q − r equals d times (1, −1, −1, 1). A positive d transfers probability to the two concordant states. A negative d transfers it to the two discordant states. For a one-hot observed state y, the Brier gain from retaining q is the dot product 2 (q − r) · (y − r) minus 4d². `sccapp.diagnostics.dependence` reports these two terms as alignment and penalty.

For a group of cells with identical counts and empirical class frequencies f, the highest possible agreement for one common decision is max(f). The smallest average four-state Brier loss is 1 − sum(f²). `sccapp.diagnostics.resolution` averages these quantities over groups with weights proportional to cell counts. The bounds apply to that set of observed labels and that exact input representation.


## Inspect the CLR readout

After the short Li run in the main README, run the following command from the repository root.

```bash
python -m examples.representations \
  results_sccapp_li/seed_0/panel_100/scCAPP/li_day0/model.pt \
  dataset/li_day0.npz \
  results_sccapp_li/readout.npz \
  --proteins IgD CD27 --max-cells 2
```

The example returns each selected antibody's learned query and its cell-specific attention output. It checks that `mean + scale * (cell_wide_term + protein_term)` reproduces the CLR prediction. Both contributions are on the standardized scale.

## Score definitions

For each held-out donor, NMSE is the mean squared difference between measured and predicted CLR values divided by each antibody's training variance, with the same 0.1 floor on the training standard deviation used during fitting. PCC is the mean of the per-antibody Pearson correlations across cells. A flat prediction for a varying target scores zero. Antibodies with constant measured values have undefined correlation and are omitted from the correlation average.

For a donor and marker pair, macro-F1 and balanced accuracy average over the states present among measured cells in the specified population. Agreement is the fraction of cells with a correct four-state decision. Evaluation requires at least 20 cells in the donor's population. Protein and state scores are first computed separately for each seed. Summary tables report the mean and sample standard deviation across seeds.
