# code/evaluate_lotus_multitask.py
# Python port of LOTUS: evaluate_lotus_multitask.R

import os
import argparse
import numpy as np
import pandas as pd

from lotuspy_rport.evaluation import cross_validation_evaluation

try:
    import pyreadr
    HAVE_PYREADR = True
except Exception:
    HAVE_PYREADR = False


def load_genes_per_disease(rdata_path):
    """
    Load tsg_per_Diseases.RData / og_per_Diseases.RData and return:
      - diseases: list[str] in R list order
      - genes_per_disease: list[list[str]] aligned with diseases
    Accepts common R structures (named list of vectors, 2-col DF, wide DF).
    """
    if not HAVE_PYREADR:
        raise RuntimeError("pyreadr is required: pip install pyreadr")
    res = pyreadr.read_r(rdata_path)
    if not res:
        raise ValueError(f"No objects found in {rdata_path}")
    obj = next(iter(res.values()))

    # Mapping-like (R list) case
    if hasattr(obj, "items"):
        diseases, lists = [], []
        for k, v in obj.items():
            diseases.append(str(k))
            if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
                vals = pd.Series(v).dropna().astype(str).tolist()
            else:
                vals = [str(v)]
            vals = [x for x in vals if x.strip() != "" and x.lower() != "na"]
            lists.append(vals)
        return diseases, lists

    # DataFrame cases
    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
        lower = [c.lower() for c in df.columns]
        # 2-col (Disease, Gene)
        if set(["disease", "gene"]).issubset(lower):
            dcol = [c for c in df.columns if c.lower() == "disease"][0]
            gcol = [c for c in df.columns if c.lower() == "gene"][0]
            groups = df.groupby(dcol)[gcol].apply(lambda s: [str(x) for x in s.dropna().astype(str).unique()])
            diseases = [str(k) for k in groups.index.tolist()]
            lists = [list(v) for v in groups.tolist()]
            return diseases, lists
        # wide: each column = disease
        diseases = [str(c) for c in df.columns]
        lists = []
        for c in df.columns:
            vals = [str(x) for x in df[c].dropna().astype(str).tolist()]
            vals = [x for x in vals if x.strip() != "" and x.lower() != "na"]
            lists.append(vals)
        return diseases, lists

    # Fallback: coerce to DF then retry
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
    # Match R parameters
    ap.add_argument("--driver_type", default="tsg", choices=["tsg", "og"])
    ap.add_argument("--task", type=int, default=2, help="1-based task index (as in R)")
    ap.add_argument("--version", default="lotus", choices=["lotus", "lotus2", "aggregation", "onetask"])
    # Paths/IO
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--outdir", default="output_py")
    # CV & seed
    ap.add_argument("--n_folds", type=int, default=2)
    ap.add_argument("--n_repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123456789)
    args = ap.parse_args()

    np.random.seed(args.seed)

    # ---- Load driver lists (.RData) ----
    perdis_path = os.path.join(args.data_root, "multitask", f"{args.driver_type}_per_Diseases.RData")
    print(f"Loading per-disease drivers: {perdis_path}  exists? {os.path.exists(perdis_path)}")
    diseases, genes_per_disease = load_genes_per_disease(perdis_path)

    # ---- Load features (exactly like R script) ----
    if args.version in ("lotus", "lotus2", "aggregation"):
        feat_path = os.path.join(args.data_root, "2020+", "features_2020.txt")
    else:  # onetask
        disease_name = diseases[args.task - 1]
        # try under data/, then fallback to data/2020+/
        cand1 = os.path.join(args.data_root, f"features_{disease_name}.txt")
        cand2 = os.path.join(args.data_root, "2020+", f"features_{disease_name}.txt")
        feat_path = cand1 if os.path.exists(cand1) else cand2

    print(f"Loading features: {feat_path}  exists? {os.path.exists(feat_path)}")
    feats = pd.read_csv(feat_path, sep="\t").fillna(0.0)
    gene_names = feats["Gene"].astype(str).values
    n_genes = gene_names.shape[0]

    if args.driver_type == "tsg":
        cols = ["Frameshift", "LOF", "Splice"]
    else:
        cols = ["Entropy.Score", "Missense.Damaging", "Missense.total"]
    X = feats[cols].to_numpy(float)

    # ---- Encode positives across tasks (global indexing, 1..T) ----
    # ind_positives <- c(ind_positives, n_genes*(i-1) + which(gene_names %in% genes_per_disease[[i]]))
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    ind_pos = []
    for i, pos_genes in enumerate(genes_per_disease, start=1):  # 1-based loop
        idxs = [gene_to_idx[g] for g in pos_genes if g in gene_to_idx]
        ind_pos.extend([n_genes * (i - 1) + j for j in idxs])
    ind_pos = np.array(sorted(set(ind_pos)), dtype=int)

    # ---- CV params ----
    n_folds = args.n_folds
    n_repeats = args.n_repeats

    # ---- Kernels ----
    ppi_path = os.path.join(args.data_root, "2020+", "PPIKernel_2020.RData")
    files = ppi_path if os.path.exists(ppi_path) else ""  # mirror R filename; allow missing

    # ---- Similarity weights by version ----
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

    files_similarity = ""
    if args.version == "lotus2":
        sim_path = os.path.join(args.data_root, "multitask", "Kernel_similarity.RData")
        files_similarity = sim_path if os.path.exists(sim_path) else ""
        if files_similarity == "":
            print("WARNING: Kernel_similarity.RData not found; LOTUS2 will behave like LOTUS similarity.")

    # ---- Kernel-mix weight (fixed in R script) ----
    weight = (1.0, 1.0)

    # ---- Evaluate (R’s cross_validation_evaluation) ----
    res = cross_validation_evaluation(
        X=X,
        positives=ind_pos,
        n_folds=n_folds,
        files=files,
        task=args.task,                   # 1-based
        files_similarity=files_similarity,
        n_repeats=n_repeats,
        alpha=alpha,
        beta=beta,
        weight=weight,
        seed=args.seed,
    )

    # ---- Write output (match R filename pattern) ----
    os.makedirs(args.outdir, exist_ok=True)
    out_name = f"evaluation_{args.version}_multitask_{args.driver_type}_type={args.task}.txt"
    out_path = os.path.join(args.outdir, out_name)
    with open(out_path, "w") as f:
        f.write(str(res) + "\n")
    print(f"\nConsistency error (mean-rank): {res:.6f}")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
