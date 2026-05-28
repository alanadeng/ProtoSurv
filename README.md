# ProtoSurv-T2D

## Create Conda Environment

```bash
conda create -n surv python=3.10 -y
conda activate surv
```
## Install Requirements
```bash
pip install -r requirements.txt
```
For mac OS:
```bash
conda install -c conda-forge numba llvmlite h5py xgboost -y
```


## Full comparison:

```bash
PYTHONPATH=. python scripts/run_multiseed_comparison.py
```


## Ablation:

```bash
PYTHONPATH=. python scripts/run_multiseed_ablation.py
```


