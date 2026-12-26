# Data Directory

Download `datasets.zip` from the [scCAPP folder on Google Drive](https://drive.google.com/drive/folders/1TTQqGrCyAPw7Gfy5UfquxGDvve_0CpSM?usp=drive_link).

Save the ZIP in the repository root next to `README.md` and run the following command from that directory.

```bash
python -m zipfile -e datasets.zip .
```

```text
scCAPP/
  dataset/
    li_day0.npz
    neurips2021.npz
    immuneaging2025_blood.npz
    immuneaging2025_bone_marrow.npz
    pediatric_bm2026.npz
```

Each file contains one dataset and its donor splits. Follow the [run examples](../README.md#run-sccapp) to train scCAPP.
