# code/evaluate_lotus.py
import os, argparse
import numpy as np
import pandas as pd
from lotuspy_rport.evaluation import cross_validation_evaluation

SUBDIR = {"2020":"2020+","cosmicv86":"CGCv86","mutsig":"MutSig","tuson":"TUSON"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver_type", default="tsg", choices=["tsg","og"])
    ap.add_argument("--dataset", default="cosmicv86", choices=["2020","cosmicv86","mutsig","tuson"])
    ap.add_argument("--ppi", default="no", choices=["yes","no","only"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--outdir", default="output_py")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=2)
    ap.add_argument("--alpha_sim", type=float, default=0.5)
    ap.add_argument("--beta_sim", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=123456789)
    args = ap.parse_args()

    data_dir = os.path.join(args.data_root, SUBDIR[args.dataset])
    features = os.path.join(data_dir, f"features_{args.dataset}.txt")
    positives = os.path.join(data_dir, f"{args.driver_type}_{args.dataset}.txt")
    ppi_file = os.path.join(data_dir, f"PPIKernel_{args.dataset}.RData")
    files = "" if args.ppi == "no" else ppi_file
    weight = {"yes":(1.0,1.0), "no":(1.0,0.0), "only":(0.0,1.0)}[args.ppi]

    print(f"driver_type = {args.driver_type}")
    print(f"dataset     = {args.dataset}")
    print(f"ppi         = {args.ppi}")
    print(f"features:   {features}  exists? {os.path.exists(features)}")
    print(f"positives:  {positives}  exists? {os.path.exists(positives)}")
    if args.ppi != "no":
        print(f"ppi_file:   {ppi_file}  exists? {os.path.exists(ppi_file)}")

    df = pd.read_csv(features, sep="\t").fillna(0)
    genes = df["Gene"].astype(str).values
    if args.driver_type == "tsg":
        X = df[["Frameshift","LOF","Splice"]].to_numpy(float)
    else:
        X = df[["Entropy.Score","Missense.Damaging","Missense.total"]].to_numpy(float)

    pos_genes = pd.read_csv(positives, sep="\t", header=None)[0].astype(str).values
    pos_idx = np.where(np.isin(genes, pos_genes))[0]

    ce = cross_validation_evaluation(
        X=X, positives=pos_idx, n_folds=args.n_folds, files=files, task=1,
        files_similarity="", n_repeats=args.n_repeats,
        alpha=args.alpha_sim, beta=args.beta_sim, weight=weight, seed=args.seed,
    )

    os.makedirs(args.outdir, exist_ok=True)
    suffix = {"yes":"", "no":"_noPPI", "only":"_noGram"}[args.ppi]
    out_txt = os.path.join(args.outdir, f"evaluate_lotus_{args.driver_type}_{args.dataset}{suffix}.txt")
    with open(out_txt, "w") as f:
        f.write(str(ce) + "\n")
    print(f"\nConsistency error (mean-rank): {ce:.6f}")
    print(f"Wrote: {out_txt}")

if __name__ == "__main__":
    main()
