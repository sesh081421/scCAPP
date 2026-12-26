# Reference panels

Each JSON file records the 500 ranked genes, retained antibody channels, lineage labels, supported pairs, thresholds and training frequencies for one study task. Use the first 100, 200 or 500 genes and a checkpoint fitted to that exact task and panel size.

Use the [donor table](donors.csv) for the fixed splits and cell counts. Participants may appear in both Immune Aging tissues. Each tissue is fitted separately with disjoint training, validation and test donors.

| Dataset | Donors, training / validation / test | Measured / retained ADT | Supported marker pairs |
|---|---|---|---:|
| Li Day 0 | 4 / 2 / 2 | 228 / 224 | 4 |
| NeurIPS 2021 | 5 / 2 / 2 | 134 / 134 | 5 |
| Immune Aging blood | 11 / 3 / 3 | 127 / 127 | 3 |
| Immune Aging bone marrow | 13 / 3 / 3 | 127 / 127 | 5 |
| Pediatric bone marrow | 5 / 2 / 2 | 144 / 138 | 5 |

## Data sources

| Dataset | Source material |
|---|---|
| `li_day0` | Li, C.-Y., Hong, Y.-J., Li, B. and Zhang, X.-F., [Benchmarking single-cell cross-omics imputation methods for surface protein expression](https://doi.org/10.5281/zenodo.12725699), CITE-PBMC-Li Day 0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `neurips2021` | [Open Problems 2021 bone marrow, GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122), paired gene expression and antibody counts |
| `immuneaging2025_blood` | [Immune Aging study](https://doi.org/10.1038/s41590-025-02241-4), [GSE299043](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299043), [CELLxGENE collection](https://cellxgene.cziscience.com/collections/cc431242-35ea-41e1-a100-41e0dec2665b) |
| `immuneaging2025_bone_marrow` | Bone marrow from the same [Immune Aging collection](https://cellxgene.cziscience.com/collections/cc431242-35ea-41e1-a100-41e0dec2665b) |
| `pediatric_bm2026` | Belderbos, M. E., [pediatric bone marrow atlas data](https://doi.org/10.5281/zenodo.18632238), [study](https://doi.org/10.1038/s41590-026-02422-9), healthy reference donors |

Please cite the original studies and dataset records when using these data. Consult the source records for reuse terms.

## Source arrays

- For Li, combine `Group1.h5ad` and `Group2.h5ad` and use `X`, `obsm.protein_expression` and `celltype.l1`.
- For Open Problems, split `layers.counts` into GEX and ADT columns. Preserve `cell_type` and derive the donor from the batch suffix, so `s1d1` belongs to `d1`.
- For Immune Aging, use `raw.X`, `uns.IA_raw_citeseq` and `author_cell_type` in each tissue.
- For pediatric marrow, align the count matrices in `healthy_ref_combined_9donors.RDS` with `ann_l2` from `20250502_Annotated_BM_map.RDS` by cell identifier. Use `individual` across technical libraries.

Training-donor RNA expression was ranked by normalized dispersion using the Seurat procedure with 20 mean-expression bins. Minimum detection was three training cells for Li and Open Problems and 20 for the other tasks. Genes with the `MT-` prefix were excluded for the latter tasks. Panel normalization uses only the retained genes. The processed files retain the original RNA counts in these columns. CLR values are computed across all measured antibody channels before output filtering. Local row identifiers replace the original cell barcodes.

## Reference conversion

Prepare a cell-aligned NPZ file with `counts`, `genes`, `cell_id`, `proteins`, `donor`, `cell_type` and `split` as in the [input guide](../examples/README.md). Include either `adt` with every measured channel or the previously computed `clr` matrix. The input can contain extra RNA columns. The converter reads the training and validation arrays only.

```bash
python -m sccapp.reference dataset/li_day0.npz configs/li_day0.json \
  runs/li_day0_200.npz --budget 200 --reference-thresholds
```

The main runner reads each dataset directly. This optional converter selects and orders columns, transforms ADT counts when supplied and builds population masks and marker indices. The `--reference-thresholds` flag restores the training boundaries after checking the training rows, values and annotations against the reference. Omit the flag to fit boundaries on new training rows. Keep test rows separate.

## Evaluated pairs

| Population | First / second marker | Supported tasks |
|---|---|---|
| B | IgD / CD27 | 5 |
| T | CD4 / CD8 | 5 |
| T | CD45RA / CD45RO | 4 |
| Monocyte | CD14 / CD16 | 4 |
| NK | CD56 / CD16 | 4 |

Three combinations lack a crossing between component means for one marker. These are CD56 in Li NK cells and CD45RO and CD14 in Immune Aging blood. The two T-cell targets use the same cell population. CD16 in monocytes and CD16 in NK cells have separate population-dependent thresholds.
