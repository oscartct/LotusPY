# code/run_lotus_multitask.py
# Python port of LOTUS: run_lotus_multitask.R

import os
import argparse
import numpy as np
import pandas as pd

from lotuspy_rport.core import lotus  # your ported core (lotus(), similarity, etc.)

# helper to read the per-disease RData in flexible formats
try:
    import pyreadr
    HAVE_PYREADR = True
except Exception:
    HAVE_PYREADR = False

SUBDIR = {"2020": "2020+", "cosmicv86": "CGCv86", "mutsig": "MutSig", "tuson": "TUSON"}


def load_genes_per_disease(rdata_path):
    """
    Load tsg_per_Diseases.RData / og_per_Diseases.RData and return:
      - diseases: list[str] in the order used by R
      - genes_per_disease: list[list[str]] aligned with diseases
    The R object is expected to be a list-like named structure (names = diseases).
    """
    if not HAVE_PYREADR:
        raise RuntimeError("pyreadr is required: pip install pyreadr")
    res = pyreadr.read_r(rdata_path)
    if not res:
        raise ValueError(f"No objects found in {rdata_path}")
    # take the first object
    obj = next(iter(res.values()))

    # Case A: it's a pandas Series-like mapping (names -> vectors)
    if hasattr(obj, "items"):
        diseases = []
        lists = []
        for k, v in obj.items():
            diseases.append(str(k))
            if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
                vals = pd.Series(v).dropna().astype(str).tolist()
            else:
                vals = [str(v)]
            # clean empties
            vals = [x for x in vals if x.strip() != "" and x.lower() != "na"]
            lists.append(vals)
        return diseases, lists

    # Case B: a DataFrame—either two columns Disease/Gene or wide matrix of genes
    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
        lower = [c.lower() for c in df.columns]
        if set(["disease", "gene"]).issubset(lower):
            dcol = [c for c in df.columns if c.lower() == "disease"][0]
            gcol = [c for c in df.columns if c.lower() == "gene"][0]
            groups = df.groupby(dcol)[gcol].apply(lambda s: [str(x) for x in s.dropna().astype(str).unique()])
            diseases = [str(k) for k in groups.index.tolist()]
            lists = [list(v) for v in groups.tolist()]
            return diseases, lists
        # else: treat each column as a disease, values are gene names (NA padded)
        diseases = [str(c) for c in df.columns]
        lists = []
        for c in df.columns:
            vals = [str(x) for x in df[c].dropna().astype(str).tolist()]
            vals = [x for x in vals if x.strip() != "" and x.lower() != "na"]
            lists.append(vals)
        return diseases, lists

    # Fallback: coerce to DataFrame then recurse
    df = pd.DataFrame(obj)
    if isinstance(df, pd.DataFrame):
        lower = [c.lower() for c in df.columns]
        if set(["disease", "gene"]).issubset(lower):
            dcol = [c for c in df.columns if c.lower() == "disease"][0]
            gcol = [c for c in df.columns if c.lower() == "gene"][0]
            groups = df.groupby(dcol)[gcol].apply(lambda s: [str(x) for x in s.dropna().astype(str).unique()])
            diseases = [str(k) for k in groups.index.tolist()]
            lists = [list(v) for v in groups.tolist()]
            return diseases, lists
        diseases = [str(c) for c in df.columns]
        lists = []
        for c in df.columns:
            vals = [str(x) for x in df[c].dropna().astype(str).tolist()]
            vals = [x for x in vals if x.strip() != "" and x.lower() != "na"]
            lists.append(vals)
        return diseases, lists

    raise ValueError(f"Unrecognized structure in {rdata_path}")


def main():
    ap = argparse.ArgumentParser()
    # Parameters in the R file:
    ap.add_argument("--task", type=int, default=1, help="1-based task index")
    ap.add_argument("--driver_type", default="tsg", choices=["tsg", "og"])
    ap.add_argument("--version", default="lotus", choices=["lotus", "lotus2", "aggregation", "onetask"])
    # Paths & IO
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--outdir", default="output_py")
    ap.add_argument("--seed", type=int, default=123456789)
    args = ap.parse_args()

    np.random.seed(args.seed)

    # ---- Load driver lists (.RData) ----
    multi_dir = os.path.join(args.data_root, "multitask")
    perdis_path = os.path.join(multi_dir, f"{args.driver_type}_per_Diseases.RData")
    print(f"Loading per-disease drivers: {perdis_path}  exists? {os.path.exists(perdis_path)}")
    diseases, genes_per_disease = load_genes_per_disease(perdis_path)

    # ---- Load features (mirrors the R logic) ----
    if args.version in ("lotus", "lotus2", "aggregation"):
        # features_2020.txt under data/2020+/
        feat_dir = os.path.join(args.data_root, "2020+")
        features_file = os.path.join(feat_dir, "features_2020.txt")
    else:  # onetask
        # features_{names(genes_per_disease)[task]}.txt; we try under data/ first, else data/2020+/ for convenience
        disease_name = diseases[args.task - 1]
        candidate1 = os.path.join(args.data_root, f"features_{disease_name}.txt")
        candidate2 = os.path.join(args.data_root, "2020+", f"features_{disease_name}.txt")
        features_file = candidate1 if os.path.exists(candidate1) else candidate2

    print(f"Loading features: {features_file}  exists? {os.path.exists(features_file)}")
    feats = pd.read_csv(features_file, sep="\t").fillna(0.0)
    gene_names = feats["Gene"].astype(str).values
    n_genes = gene_names.shape[0]

    if args.driver_type == "tsg":
        cols = ["Frameshift", "LOF", "Splice"]
    else:
        cols = ["Entropy.Score", "Missense.Damaging", "Missense.total"]
    X = feats[cols].to_numpy(float)

    # ---- Encode positives across tasks (global indexing) ----
    # for i in 1..length(genes_per_disease):
    #   ind_positives <- c(ind_positives, n_genes*(i-1) + which(gene_names %in% genes_per_disease[[i]]))
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    ind_pos = []
    for i, pos_genes in enumerate(genes_per_disease, start=1):  # 1-based loop like R
        idxs = [gene_to_idx[g] for g in pos_genes if g in gene_to_idx]
        ind_pos.extend([n_genes * (i - 1) + j for j in idxs])
    ind_pos = np.array(sorted(set(ind_pos)), dtype=int)

    # ---- Cross-validation parameter in the R file (passed to lotus()) ----
    n_folds = 2

    # ---- Kernels ----
    # files <- 'PPIKernel_2020.RData' in R. We'll try to use it if it exists; otherwise, fall back to no-PPI.
    ppi_path = os.path.join(os.path.join(args.data_root, "2020+"), "PPIKernel_2020.RData")
    files = ppi_path if os.path.exists(ppi_path) else ""

    # ---- Similarity weights per version ----
    if args.version == "lotus":
        alpha, beta = 0.5, 0.5
    elif args.version == "lotus2":
        alpha, beta = 1.0, 1.0
    elif args.version == "aggregation":
        alpha, beta = 0.0, 1.0
    elif args.version == "onetask":
        alpha, beta = 1.0, 0.0
    else:
        raise ValueError("Unknown version")

    # files_similarity <- '' ; if lotus2 -> 'Kernel_similarity.RData'
    files_similarity = ""
    if args.version == "lotus2":
        sim_path = os.path.join(os.path.join(args.data_root, "multitask"), "Kernel_similarity.RData")
        files_similarity = sim_path if os.path.exists(sim_path) else ""
        if files_similarity == "":
            print("WARNING: Kernel_similarity.RData not found; LOTUS2 will reduce to LOTUS-like similarity.")

    # weight <- c(1,1)
    weight = (1.0, 1.0)

    # ---- Call LOTUS ----
    # In the R script, task is defined but not passed (defaults to 1). We'll pass it explicitly.
    # Note: the R script passes n_repeats=n_repeats here, but lotus() in lotus.R does not take n_repeats.
    scores = lotus(
        X=X,
        positives=ind_pos,
        n_folds=n_folds,
        files=files,
        task=args.task,
        files_similarity=files_similarity,
        alpha=alpha,
        beta=beta,
        weight=weight,
    )

    # ---- Save output ----
    # R saves an .RData with 'scores'. We'll save a TSV ranking for the chosen task:
    # candidates = all genes in this task that are NOT in that task's positives
    task_idx0 = args.task - 1  # 0-based
    task_block_start = task_idx0 * n_genes
    task_pos_within = [p - task_block_start for p in ind_pos
                       if (p >= task_block_start and p < task_block_start + n_genes)]
    task_pos_within = np.unique([i for i in task_pos_within if 0 <= i < n_genes])
    cand_idx = np.setdiff1d(np.arange(n_genes, dtype=int), task_pos_within, assume_unique=False)

    ranked = pd.DataFrame({"Gene": gene_names[cand_idx], "Score": scores}).sort_values("Score", ascending=True if scores.ndim == 0 else False)
    # NOTE: kernlab's decision_function was used in R; larger = more positive-like (TSG/OG-like).
    # Our core returns SVC decision_function, so we sort descending:
    ranked = ranked.sort_values("Score", ascending=False)

    os.makedirs(args.outdir, exist_ok=True)
    out_name = f"run_{args.version}_multitask_{args.driver_type}_task={args.task}.tsv"
    out_path = os.path.join(args.outdir, out_name)
    ranked.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    main()
