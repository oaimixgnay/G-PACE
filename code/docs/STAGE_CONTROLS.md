# Stage controls and reproducibility

## Reference checks

Run from the repository root under Linux after installing the dependencies in the main README. Use Python 3.10 or newer. These checks use supplied files and do not access remote storage.

```bash
bash workflows/verify_manuscript.sh
# Or run only the new checks
python scripts/verify_budget.py
python scripts/verify_stage_controls.py
```

The [reference directory](../data/source_data/stage_controls/) includes Table_S18.csv and Table_S26.csv through Table_S31.csv extracted from the supplementary workbook. The other CSVs contain the archived numerical inputs to the checks. NG_review denotes NG split or environment outputs, review denotes G2F window controls and the NG data audit, and stage_review denotes exposure variants and trial descriptors.

| Table | What the check computes | Input |
|---|---|---|
| S18 | Replays 2,000 random subsets per feasible fraction and budget in each of 22 environments. Checks all 11 summary rows against both the repository and the supplement. | Supplied G2F predictions, NumPy seed 20260915 |
| S26 | Averages NG split metrics and compares the G2F CPU summary with each model row. | NG split and G2F control summaries |
| S27 | Averages paired G-PACE minus control differences over splits within environment, then resamples environments 5,000 times with seed 20261016. | Environment statistics, six scenarios, two controls, four metrics |
| S28 | Matches six stage scales and four cyclic shifts to the archived model summaries. Zero shift is the calendar control. | G2F CPU summaries |
| S29 | Checks centered, fixed-reference and residualized variants where applicable. Recomputes G2F gain intervals from environment differences. | NG split metrics, G2F summaries and environment statistics |
| S30 | Checks 12 variables and six environment pairs against the archived audit or recalculates them from processed NG records and daily arrays. | 224 records, 56 genotypes, four environments |
| S31 | Recomputes Spearman correlations, two-sided permutation P values (9,999 permutations, seed 20261228) and Benjamini–Hochberg q values within families of 18 and 12 tests. | NG and G2F environment-level changes in PCC and descriptors |

The primary G2F comparison uses a GPU yield model. The matched CPU controls share records, seeds and CatBoost settings. Their G-PACE Top-10% gains are 0.938 and 0.9406 t ha⁻¹, respectively. Predictions are averaged by record over three seeds before selection. Within-environment PCC is aggregated on the Fisher z scale for S26. S27 averages the paired differences on the correlation scale. The paired percentile intervals are unadjusted. NG Day 1 is the first supplied daily record. G2F day 0 is the sowing date. For the external NG new-genotype cohort, archived exposure labels repeat across four environments, while yields and daily sequences vary.

## Processed inputs

From the code directory, set GPACE_PROCESSED to the sibling processed directory. Earlier NG exports used the internal alias mean_residual_hybrid_catboost. The NG prediction archive uses g_pace.

```bash
export GPACE_PROCESSED="$(cd ../processed && pwd)"
(cd "$GPACE_PROCESSED" && sha256sum -c SHA256SUMS.txt)
python scripts/verify_stage_controls.py --processed "$GPACE_PROCESSED"
```

## Refit the models

Full fitting is separate from reference checks. Install the training dependencies and use the original data under their applicable terms. The isolated study implementations in [experiments/stage_controls](../experiments/stage_controls/) include their own feature transforms and configurations. The reference runs used Python 3.10, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2 and CatBoost 1.2.10. NG used PyTorch 2.5.1 with CUDA. Use a compatible environment and Linux with flock.

```bash
# Set GPACE_PROCESSED as above. NG uses the supplied partitions.
bash workflows/stage_controls.sh ng --audit
DEVICE=cuda bash workflows/stage_controls.sh ng

# Generate G2F cross-fit caches from the original inputs if needed.
bash workflows/g2f.sh /absolute/path/to/original_G2F
export GPACE_G2F_EVAL="$PWD/outputs/g2f_2024_tcn_film_gpace_only_day100/evaluation"
bash workflows/stage_controls.sh g2f_windows
bash workflows/stage_controls.sh g2f_variants
```

The G2F commands require the evaluation manifest, yield predictions and 21 exposure cache files from the main training run. Trained weights and cross-fitting caches are excluded from the processed data archive. NG trains the matched no-stage, full, PCA-11, centered and fixed-panel variants. The G2F windows job evaluates PCA-11, scale and timing controls. The variants job evaluates centering and ridge residualization. Its initial NG associations use the bundled per-run paired differences. Fresh outputs go to each experiment's results/ directory and do not overwrite archived tables. Hardware and software versions can affect fresh fits.
