# G-PACE processed NG and G2F data

This package contains the model inputs, evaluation splits, and prediction results for the NG and G2F maize yield prediction experiments in G-PACE. G2F inputs cover days 0 through 99 from sowing. NG inputs use the first 100 supplied daily observations in chronological order.

## Release data-v1.1

The model column in the NG prediction archive uses `g_pace`. The CLI requires explicit raw input paths for fresh exports. To reproduce the additional analyses, use the matching code snapshot and see `docs/STAGE_CONTROLS.md`. Extract this archive to a directory containing NG/ and G2F/ and set GPACE_PROCESSED to that directory. The additional reference tables and statistics ship with the code.

## Dataset dimensions

| Item | NG | G2F |
| --- | ---: | ---: |
| Genotype-environment records | 6,757 | 87,625 |
| Historical/internal training records | 6,150 | 78,139 |
| External test records | 383 + 224 | 9,486 |
| Rows in the supplied genotype matrix | 302 | 5,899 |
| SNP markers | 41,722 | 2,425 |
| Environments in the daily input tensor | 37 | 244 |
| Days per environment | 100 | 100 |
| Daily environmental channels | 23 | 10 |

The G2F genotype matrix contains the supplied hybrid genotype bank. The 2024 test cohort contains 1,063 hybrids in 22 environments.

## Files in each dataset directory

| File | Contents |
| --- | --- |
| `records.csv` | Sample identifiers, yield, auxiliary stage-exposure labels, metadata, and array indices. Each row represents one genotype-environment combination. Yield (`grain.yield`) is in Mg/ha, equivalent to tonnes per hectare. |
| `genotypes.npz` | SNP matrix and genotype/marker identifiers. |
| `environment_sequences.npz` | Daily environmental tensor, environment identifiers, channel names, and sequence lengths. |
| `split_assignments.csv` | Record-level training and test assignments for each evaluation protocol and split. |
| `source_file_sha256.json` | Original input filenames and SHA-256 checksums used to identify the source data version. |
| `data_audit.json` | Sample counts, filtering counts, missing-value processing counts, and input dimensions. |

The NG directory also contains `genotype_partitions.csv` and `environment_partitions.csv`, which specify the genotype and environment membership of the ten supplied partitions.

### Sample identifiers and array indices

`records.csv` contains:

- `row_index`: zero-based row position in the exported record table.
- `record_id`: unique record identifier used to match inputs, splits, and predictions.
- `Experiment`: environment identifier.
- `Variety_ID`: genotype or hybrid identifier.
- `genotype_index`: zero-based row index into the SNP matrix.
- `environment_index`: zero-based row index into the environmental tensor.
- `scenario`: dataset cohort identifier.

G2F also includes `Year` and `Date_Planted`. Historical training records are from 2014–2023; test records are from 2024.

### SNP matrix

`genotypes.npz` contains three arrays:

- `values`: SNP values with shape `[genotypes, markers]`.
- `genotype_ids`: genotype identifier for each matrix row.
- `marker_names`: SNP identifier for each matrix column.

NG uses the supplied 0/1/2 genotype coding. G2F uses the supplied numerical genotype coding; missing marker values are filled with marker means calculated from the supplied genotype bank.

### Daily environmental tensor

`environment_sequences.npz` contains:

- `values`: environmental values with shape `[environments, 100, channels]`.
- `environment_ids`: identifier for each environment.
- `feature_names`: ordered channel names.
- `lengths`: number of valid days for each environment.

Values retain their original channel units. Missing daily values are stored as NaN. Environmental imputation, scaling, and PCA are fitted on the corresponding training partition during model fitting.

NG includes the soil-water channels `soil.median3060`, `soil.30`, and `soil.60`. The loader selects the WD or WW source columns according to the environment's water treatment; this mapping is implemented in `src/gpace/data.py`. The complete ordered list of 23 channels is stored in `feature_names`.

G2F includes `T2M_MIN`, `T2M_MAX`, `T2M`, `RH2M`, `PRECTOTCORR`, `ALLSKY_SFC_PAR_TOT`, `GWETROOT`, `WS2M`, `T2MDEW`, and calculated `VPD_KPA`. `GWETROOT` represents root-zone wetness.

## Training and test assignments

NG contains ten supplied partitions. Each partition has 4,000 training records and three test sets:

| Role in `split_assignments.csv` | Prediction setting | Records per split |
| --- | --- | ---: |
| `cv0` | Known genotypes in held-out environments | 1,000 |
| `cv1` | Held-out genotypes in known environments | 920 |
| `cv00` | Held-out genotypes in held-out environments | 230 |

The three test sets share the same 4,000 training records within each partition. The NG final external evaluation uses all 6,150 internal records for training and two test cohorts: `external_g_ne` (383 records) and `external_ng_ne` (224 records).

G2F uses 78,139 historical records for training and 9,486 labeled 2024 records for testing. Their roles are `train` and `test_2024`.

`split_assignments.csv` specifies model evaluation partitions. Early-stopping validation groups and cross-fitting folds are generated within the training data by the model code.

## Auxiliary stage-exposure labels

The eleven stage-exposure columns in `records.csv` are `Tnight.Early`, `Tnight.Flo`, `Tnight.Fill`, `Ri.Early`, `Ri.Flo`, `Ri.Fill`, `Psi.Flo`, `Psi.Fill`, `Tmax.Early`, `Tmax.Flo`, and `Tmax.Fill`.

NG uses the stage-exposure indices supplied with the original dataset. G2F training labels are calculated from historical pollen/silking days after sowing and daily environmental data. The label definitions are implemented in `src/gpace/g2f.py`.

G-PACE uses training stage labels to fit the stage model and generates out-of-fold stage predictions for yield-model training. Test stage exposures are predicted from genotype and daily environmental inputs. Observed NG test stage labels are retained for reconstruction diagnostics. G2F 2024 stage labels are NaN, and 2024 yield values are used only for evaluation.

## Loading the input arrays

Run this example from the extracted package directory:

```python
import numpy as np
import pandas as pd

records = pd.read_csv('NG/records.csv')

with np.load('NG/genotypes.npz', allow_pickle=False) as a:
    G = a['values']
    genotype_ids = a['genotype_ids']

with np.load('NG/environment_sequences.npz', allow_pickle=False) as a:
    E = a['values']
    feature_names = a['feature_names']

row = records.iloc[0]
genotype_input = G[int(row['genotype_index'])]
environment_input = E[int(row['environment_index'])]
```

## Prediction results

Both prediction files contain results for seeds 2026, 2027, and 2028.

| File | Contents |
| --- | --- |
| `reference_predictions/ng_gpace_predictions.csv.gz` | 66,321 NG predictions across ten supplied splits and two external cohorts. The G-PACE model label is `g_pace`. Earlier exports used the internal alias `mean_residual_hybrid_catboost` for these same predictions. |
| `reference_predictions/g2f_combined_predictions.csv.gz` | 170,748 G2F predictions for six models on the same 9,486 test records. The G-PACE model label is `g_pace`. |

The six G2F model labels are `g_pace`, `e2e_catboost`, `ec_gblup`, `reaction_norm_rff`, `ceris_jgra`, and `geformer_style`.

Prediction records include sample identifiers, observed yield, predicted yield, scenario, seed, and model label. NG also includes the supplied split number. Use `record_id` to match prediction records to the input table. Calculate per-seed metrics separately; calculate ensemble metrics after averaging predictions across seeds for each record and evaluation setting.

## Configurations and preprocessing code

- `configs/ng_day100.json` and `configs/g2f_day100.json`: model architectures and fixed training parameters used in the experiments.
- `configs/expected_input_sha256.json`: expected checksums for the original NG and G2F input files.
- `src/gpace/`: data loading, preprocessing, model fitting, and evaluation code.
- `BUNDLE_PROVENANCE.json`: name and SHA-256 checksum of the source code package used for this release.
- `SHA256SUMS.txt`: checksums for the files in this package.

The data export was checked for file integrity, array dimensions, sample identifier alignment, training/test assignments, and agreement between prediction-record labels and input-record yields. Trained model weights and cross-fitting cache files are excluded from this data package.
