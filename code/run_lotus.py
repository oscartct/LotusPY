# code/run_lotus.py
import os
import argparse
import numpy as np
import pandas as pd

from lotuspy_rport.core import lotus

SUBDIR = {"2020":"2020+","cosmicv86":"CGCv86","mutsig":"MutSig","tuson":"TUSON"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver_type", default="tsg", choices=["tsg","og"])
    ap.add_argument("--dataset", default="cosmicv86", choices=["2020","cosmicv86","mutsig","tuson"])
    ap.add_argument("--ppi", default="no", choices=["yes","no","only"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--outdir", default="output_py")
    ap.add_argument("--seed", type=int, default=123456789)
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)

    data_dir = os.path.join(args.data_root, SUBDIR[args.dataset])
    features_file  = os.path.join(data_dir, f"features_{args.dataset}.txt")
    positives_file = os.path.join(data_dir, f"{args.driver_type}_{args.dataset}.txt")
    ppi_file       = os.path.join(data_dir, f"PPIKernel_{args.dataset}.RData")

    print(f"driver_type = {args.driver_type}")
    print(f"dataset     = {args.dataset}")
    print(f"ppi         = {args.ppi}")
    print(f"features:   {features_file}  exists? {os.path.exists(features_file)}")
    print(f"positives:  {positives_file}  exists? {os.path.exists(positives_file)}")
    if args.ppi != "no":
        print(f"ppi_file:   {ppi_file}  exists? {os.path.exists(ppi_file)}")

    # load features
    df = pd.read_csv(features_file, sep="\t").fillna(0)
    genes = df["Gene"].astype(str).values
    if args.driver_type == "tsg":
        cols = ["Frameshift","LOF","Splice"]
    else:
        cols = ["Entropy.Score","Missense.Damaging","Missense.total"]
    X = df[cols].to_numpy(float)

    # positives (0-based indices)
    pos_genes = pd.read_csv(positives_file, sep="\t", header=None)[0].astype(str).values
    pos_idx = np.where(np.isin(genes, pos_genes))[0]

    # weights for kernel mixing (feature vs PPI)
    weight = {"yes": (1.0, 1.0), "no": (1.0, 0.0), "only": (0.0, 1.0)}[args.ppi]
    files_arg = "" if args.ppi == "no" else ppi_file

    # run LOTUS (single-task => task=1; files_similarity empty)
    scores = lotus(X=X,
                   positives=pos_idx,     # 0-based, single-task
                   n_folds=5,
                   files=files_arg,
                   task=1,
                   files_similarity='',
                   alpha=0.5, beta=0.5,
                   weight=weight)

    # build candidate list (exclude training positives)
    all_idx = np.arange(len(genes))
    cand_idx = np.setdiff1d(all_idx, pos_idx, assume_unique=False)
    ranked = pd.DataFrame({
        "Gene": genes[cand_idx],
        "Score": scores
    }).sort_values("Score", ascending=False)

    os.makedirs(args.outdir, exist_ok=True)
    suffix = {"yes":"", "no":"_noPPI", "only":"_noGram"}[args.ppi]
    out_path = os.path.join(args.outdir, f"run_lotus_{args.driver_type}_{args.dataset}{suffix}.tsv")
    ranked.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    main()
