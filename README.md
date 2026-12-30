# G-PACE

Phenology-Supervised Genomic Prediction of Maize Yield and Within-Environment Genotype Selection across Multi-Environment Trials

This archive contains the complete analysis repository (code v0.2.3) in [code](code/README.md) and the processed NG and G2F data (data-v1.1) in [processed](processed/README.md).

## Verify the supplied results

Run from this directory on Linux or WSL with Python 3.10 or newer in an isolated environment.

```bash
(cd processed && sha256sum -c SHA256SUMS.txt)
cd code
python -m pip install -e .
bash workflows/verify_manuscript.sh --processed "$(cd ../processed && pwd)"
```

The checks use archived predictions and summary statistics. See [analysis details](code/docs/STAGE_CONTROLS.md) for the inputs needed to refit the models. Original raw datasets, trained weights and full cross-fitting caches are not distributed.
