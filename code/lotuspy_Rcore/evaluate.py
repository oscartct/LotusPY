# code/lotuspy_rport/evaluation.py
import numpy as np
from sklearn.metrics import roc_auc_score
from .core import lotus

def cross_validation_evaluation(
    X,
    positives,
    n_folds=5,
    files="",
    task=1,
    files_similarity="",
    n_repeats=1,
    alpha=0.5,
    beta=0.5,
    weight=(1.0, 1.0),
    seed=123456789,
):
    """
    Python port of evaluation.R::cross_validation_evaluation()

    Inputs:
      - X: (n_genes x d) feature matrix
      - positives: 1D array of integer indices for known drivers (0-based global indexing)
      - task: 1-based task index (same as R)
      - files: PPI kernel path(s) ('' or list/str). If '', no PPI is used.
      - files_similarity: similarity matrix path(s) for multitask ('' for single-task)
      - alpha, beta: weights for similarity matrix (alpha*I + beta*11^T)
      - weight: (alpha_feat, beta_ppi) for feature vs external kernels (as in lotus.R)
      - n_folds, n_repeats: CV settings

    Output:
      - meanrank (float): (n_genes - n_pos) * (1 - mean AUC), same as R
    """
    rng = np.random.RandomState(seed)
    X = np.asarray(X)
    positives = np.asarray(positives, dtype=int)

    n_genes = X.shape[0]
    # infer number of tasks like the R code
    n_task = int(np.ceil((positives.max() + 1) / n_genes)) if positives.size else 1

    # task-specific positives (global indices that fall inside the chosen task block)
    t0 = int(task) - 1
    in_task = positives[(positives > (n_genes * t0)) & (positives <= (n_genes * (t0 + 1)))]
    n_pos = in_task.size
    if n_pos == 0:
        # No positives for this task → undefined; mirror R by returning a neutral value
        return float("nan")

    # make folds over these task-specific positives (their positions within in_task)
    fold_indices = []
    for _ in range(n_repeats):
        perm = rng.permutation(n_pos)
        parts = np.array_split(perm, n_folds)
        fold_indices.extend(parts)

    # collect per-iteration AUCs
    aucs = []

    for iter_idx, held_positions in enumerate(fold_indices, start=1):
        # echo progress like R: -iteration i -
        print(f"-iteration {iter_idx} -", end="", flush=True)

        # convert held positions (within in_task) to global indices
        held_global = in_task[held_positions]

        # cvposset = all positives except the held-out ones (global indexing)
        cvposset = np.setdiff1d(positives, held_global, assume_unique=False)

        # run LOTUS: scores for candidate genes in this task (unknowns only)
        scores = lotus(
            X=X,
            positives=cvposset,
            n_folds=n_folds,
            files=files,
            task=task,
            files_similarity=files_similarity,
            alpha=alpha,
            beta=beta,
            weight=weight,
        )

        # build the candidate index list for this fold (within-task gene indices)
        # Candidates = all [0..n_genes-1] for this task, except those in training positives (mapped to within-task)
        within_train_pos = (cvposset % n_genes) if n_task > 1 else (cvposset)
        # keep only those within the chosen task block
        within_train_pos = within_train_pos[(cvposset >= t0 * n_genes) & (cvposset < (t0 + 1) * n_genes)]
        within_train_pos = np.unique(within_train_pos)

        cand_within = np.setdiff1d(np.arange(n_genes, dtype=int), within_train_pos, assume_unique=False)

        # labels for candidates: 1 if a held-out positive (within-task), else 0
        held_within = (held_global - t0 * n_genes)
        y = np.isin(cand_within, held_within).astype(int)

        # guard against degenerate folds
        if y.max() == y.min():
            continue

        # AUC for this fold
        auc = roc_auc_score(y, scores)
        aucs.append(auc)

    if not aucs:
        return float("nan")

    mean_auc = float(np.mean(aucs))
    meanrank = (n_genes - n_pos) * (1.0 - mean_auc)
    return meanrank
