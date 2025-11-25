# LOTUS (Python reimplementation)

This is a Python reimplementation of **LOTUS**, a method for ranking cancer driver genes (tumor suppressors and oncogenes), originally released in **R**.

- 📄 **Paper (preprint):** *LOTUS: A single- and multitask machine learning algorithm for the prediction of cancer driver genes*
- 🔗 **Original R repository:** https://github.com/LOTUSproject

---

## Quick start

### 1. Setup

Create and activate a virtual environment, then install dependencies:

    python -m venv .venv
    source .venv/bin/activate           # on Windows: .venv\Scripts\activate
    pip install -r requirements.txt

---

## Data layout

Expected directory structure:

    data/
      2020+/
        features_2020.txt
        PPIKernel_2020.RData          # optional; required for PPI=yes
      CGCv86/
        features_cosmicv86.txt
        og_cosmicv86.txt
        tsg_cosmicv86.txt
      MutSig/
        features_mutsig.txt
        og_mutsig.txt
        tsg_mutsig.txt
      TUSON/
        features_tuson.txt
        og_tuson.txt
        tsg_tuson.txt
      multitask/
        tsg_per_Diseases.RData
        og_per_Diseases.RData
        Kernel_similarity.RData       # required for LOTUS2

---

## How to use

### Single-task (pan-cancer)

#### Rank genes

    python code/run_lotus.py --driver_type tsg --dataset cosmicv86 --ppi no --outdir output_py
    python code/run_lotus.py --driver_type og  --dataset cosmicv86 --ppi no --outdir output_py

#### Evaluate consistency error (CE)

    python code/evaluate_lotus.py --driver_type tsg --dataset cosmicv86 --ppi no --outdir output_py
    python code/evaluate_lotus.py --driver_type og  --dataset cosmicv86 --ppi no --outdir output_py

---

### Multitask (per-cancer)

#### Rank for one disease (by task index)

Available versions: `lotus` | `lotus2` | `aggregation` | `onetask`

    python code/run_lotus_multitask.py --driver_type tsg --task 1 --version lotus --outdir output_py

#### Evaluate consistency error (CE) for a disease

    python code/evaluate_lotus_multitask.py --driver_type tsg --task 2 --version lotus --n_folds 2 --n_repeats 1 --outdir output_py

---

## Citation

O. Collier, V. Stoven, and J.-P. Vert.  
**LOTUS: a Single- and Multitask Machine Learning Algorithm for the Prediction of Cancer Driver Genes.** *bioRxiv* 398537.



