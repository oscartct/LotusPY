# code/lotuspy_rport/core.py
import os
import numpy as np
import pandas as pd

try:
    import pyreadr  # for reading .RData PPI/similarity matrices
    _HAVE_PYREADR = True
except Exception:
    _HAVE_PYREADR = False

from sklearn.svm import SVC


def similarity_matrix(n_task: int,
                      files_similarity,
                      alpha: float = 0.5,
                      beta: float = 0.5) -> np.ndarray:
    """
    Python port of similarity_matrix() in lotus.R.
    Builds K_similarity = alpha*I + beta*11^T, then (optionally) averages in any
    extra similarity matrices loaded from files_similarity ('.RData' files).
    """
    K = alpha * np.eye(n_task) + beta * np.ones((n_task, n_task), dtype=float)

    if files_similarity and len(str(files_similarity).strip()) > 0:
        if isinstance(files_similarity, (str, os.PathLike)):
            files_similarity = [files_similarity]
        mats = []
        for f in files_similarity:
            M = load_rdata_matrix(f)
            if M.shape != (n_task, n_task):
                raise ValueError(f"Similarity matrix {f} shape {M.shape} "
                                 f"does not match n_task={n_task}")
            mats.append(M)
        # average: (base + sum(M_i)) / (n_files + 1)
        if mats:
            K = (K + sum(mats)) / (len(mats) + 1.0)

    return K


def load_rdata_matrix(path: str) -> np.ndarray:
    """
    Equivalent to loadRData() in lotus.R, but returns a numpy array.
    Expects the .RData to contain a single matrix-like object.
    """
    if not _HAVE_PYREADR:
        raise RuntimeError("pyreadr is required to read .RData files. "
                           "Install with: pip install pyreadr")
    res = pyreadr.read_r(path)
    if len(res) == 0:
        raise ValueError(f"No objects found in {path}")
    # take the first object
    obj = next(iter(res.values()))
    if hasattr(obj, "to_numpy"):
        arr = obj.to_numpy()
    else:
        arr = np.array(obj)
    return np.asarray(arr, dtype=float)


def _scale_columns(X: np.ndarray) -> np.ndarray:
    """z-score columns (like scale(x) in R)."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def kernel_matrix(X: np.ndarray,
                  files,
                  n_zero: int,
                  weight=(1.0, 0.0)) -> np.ndarray:
    """
    Python port of Kernel_matrix() in lotus.R.
    - X: (n_genes + n_zero) x d features; last n_zero rows are zeros.
    - Build base linear kernel from scaled(X) and mix with any external kernels
      (e.g., PPI) loaded from 'files' ('.RData').
    - Returns a square kernel of size (n_genes + n_zero).
    """
    X = np.asarray(X, dtype=float)
    n_total, d = X.shape
    n_genes = n_total - n_zero

    # keep only columns with any non-zero (as in R)
    keep = (np.abs(X).sum(axis=0) > 0)
    Xred = X[:, keep]
    if Xred.size == 0:
        # fall back to all-zero matrix if nothing left
        base = np.zeros((n_total, n_total), dtype=float)
    else:
        Xs = _scale_columns(Xred)
        base = (Xs @ Xs.T) / (n_total * Xs.shape[1])

    K = weight[0] * base

    # external kernels (RData), sized n_genes x n_genes; embed into top-left
    if files and len(str(files).strip()) > 0:
        if isinstance(files, (str, os.PathLike)):
            files = [files]
        Ks = []
        for f in files:
            Kext = np.eye(n_total, dtype=float)
            Kload = load_rdata_matrix(f)
            if Kload.shape[0] < n_genes or Kload.shape[1] < n_genes:
                raise ValueError(f"Kernel from {f} has shape {Kload.shape}, "
                                 f"expected at least ({n_genes},{n_genes})")
            Kext[:n_genes, :n_genes] = Kload[:n_genes, :n_genes]
            Ks.append(Kext)
        # add all external kernels with weight[1] each, then average with base
        for Kext in Ks:
            K = K + weight[1] * Kext
        K = K / (len(Ks) + 1.0)

    return K


def _index_to_task_and_within(idx: int, n_genes: int, n_zero: int):
    """
    Convert a flattened sample index into (task_index, within_task_index).
    Here we use 0-based indices in Python.
    """
    block = n_genes + n_zero
    task = idx // block
    within = idx % block
    return task, within


def lotus_svm(X: np.ndarray,
               positives: np.ndarray,
               cost: float,
               files,
               K_similarity: np.ndarray,
               task: int,
               weight=(1.0, 1.0),
               n_zero: int = 40):
    """
    Python port of lotus_svm() (supervised SVM with synthetic zero-negatives).
    - X: (n_genes x d) feature matrix for a single dataset (or per task concatenation if multitask).
    - positives: 0-based indices of known drivers in the *global* indexing over tasks
                 (for single-task runs, these are just gene indices [0..n_genes-1]).
    - cost: C parameter for SVC.
    - files: external kernel(s) path(s) ('.RData'), may be ''/None for no PPI.
    - K_similarity: (n_task x n_task) similarity matrix.
    - task: 1-based index of target task (R style); we’ll subtract 1 internally.
    - weight: (alpha_for_feature_gram, beta_for_external_kernel).
    Returns decision scores for candidate genes in the requested task.
    """
    n_genes = X.shape[0]
    n_task = K_similarity.shape[0]

    # build X_zero with n_zero rows appended
    X_zero = np.vstack([X, np.zeros((n_zero, X.shape[1]))])

    # negatives: for each task, indices of the synthetic zeros in that block
    # global sample space has size (n_genes + n_zero) * n_task
    block = n_genes + n_zero
    negatives = []
    for t in range(n_task):
        start = t * block + n_genes
        negatives.extend(range(start, start + n_zero))
    negatives = np.array(negatives, dtype=int)

    # adjust positives to account for inserted zeros per task
    positives = np.array(positives, dtype=int).copy()
    for i in range(len(positives)):
        t_i = positives[i] // n_genes           # 0-based task
        idx_i = positives[i] % n_genes          # within-task gene idx
        positives[i] = t_i * block + idx_i      # shift by zeros per previous tasks

    # candidates = all *gene* indices (not zeros) in target task minus positives
    # 'task' is 1-based in R; convert to 0-based:
    task0 = int(task) - 1
    start_gene = task0 * block
    candidates = np.setdiff1d(np.arange(start_gene, start_gene + n_genes, dtype=int),
                              positives, assume_unique=False)

    # base kernel across (n_genes + n_zero) rows (single block),
    # then expand to cross-task kernel via K_similarity multiplier
    K_base = kernel_matrix(X_zero, files, n_zero=n_zero, weight=weight)

    def pair_kernel(i: int, j: int) -> float:
        tx, ix = _index_to_task_and_within(i, n_genes, n_zero)
        ty, iy = _index_to_task_and_within(j, n_genes, n_zero)
        return float(K_base[ix, iy] * K_similarity[tx, ty])

    # Build Gram over training samples (positives + negatives)
    train_idx = np.concatenate([positives, negatives]).astype(int)
    n_train = train_idx.size
    K_train = np.empty((n_train, n_train), dtype=float)
    for a in range(n_train):
        ia = train_idx[a]
        # symmetry: fill row a from 0..a and mirror
        for b in range(a + 1):
            ib = train_idx[b]
            val = pair_kernel(ia, ib)
            K_train[a, b] = val
            K_train[b, a] = val

    # labels: positives -> 1, negatives -> 0 (as in R's C-svc)
    y = np.concatenate([np.ones(len(positives), dtype=int),
                        np.zeros(len(negatives), dtype=int)])

    # scikit-learn SVC with precomputed kernel
    clf = SVC(C=cost, kernel='precomputed', probability=False, shrinking=False)
    clf.fit(K_train, y)

    # Predict decision scores for candidates
    n_cand = candidates.size
    K_test = np.empty((n_cand, n_train), dtype=float)
    for i in range(n_cand):
        ic = candidates[i]
        for j in range(n_train):
            ij = train_idx[j]
            K_test[i, j] = pair_kernel(ic, ij)

    scores = clf.decision_function(K_test).ravel()
    return scores


def lotus(X: np.ndarray,
          positives: np.ndarray,
          n_folds: int = 2,
          files='',
          task: int = 1,
          files_similarity='',
          alpha: float = 0.5,
          beta: float = 0.5,
          weight=(1.0, 1.0)):
    """
    Python port of lotus() in lotus.R. It:
    - builds K_similarity (multitask)
    - tunes C over a grid using CV_performance
    - calls lotus_svm with the best C
    Returns: scores (decision values) for candidate genes in the chosen task.
    """
    n_genes = X.shape[0]
    # infer n_task from 'positives' like the R code (global indexing):
    # In Python we’ll fall back to 1 if indices are < n_genes
    if np.max(positives) < n_genes:
        n_task = 1
    else:
        n_task = int(np.max(positives) // n_genes) + 1

    K_sim = similarity_matrix(n_task=n_task,
                              files_similarity=files_similarity,
                              alpha=alpha, beta=beta)

    # grid for C = sqrt(2) ** np.arange(-5,6)
    cost_list = (np.sqrt(2.0) ** np.arange(-5, 6)).astype(float)

    # we’ll approximate CV_performance(meanrank) by AUC-based rank like R.
    # For parity, I’ll implement a light version here (single-task typical usage).
    def cv_performance(cost_val: float) -> float:
        """
        Evaluate lotus_svm under CV on positives for the chosen task,
        compute mean rank proxy via AUC (like R’s CV_performance).
        """
        from sklearn.metrics import roc_auc_score

        # specific positives for the chosen task
        # (global positives that fall inside the 'task' block of size n_genes)
        task0 = int(task) - 1
        in_task = positives[(positives >= task0 * n_genes) &
                            (positives < (task0 + 1) * n_genes)]
        n_spec = in_task.size
        if n_spec == 0:
            # fallback: nothing to tune
            return 1e9

        # folds over indices [0..n_spec-1]
        idx = np.arange(n_spec)
        folds = np.array_split(idx[np.random.permutation(n_spec)], n_folds)
        aucs = []
        for f in folds:
            # hold out these task-positives
            cvpos = np.setdiff1d(positives, in_task[f] + task0 * 0, assume_unique=False)
            # get scores for candidates in 'task'
            scores = lotus_svm(X, cvpos, cost_val, files, K_sim, task, weight)
            # build labels for candidates in 'task' (1 if held-out positive)
            # candidates are exactly [task_block..task_block+n_genes) minus cvpos (mapped)
            block = n_genes  # candidate space size
            # label array length == number of candidates scored
            # reconstruct which within-task indices were held out
            held_within = (in_task[f] - task0 * n_genes)
            # build y: 1 where candidate index is in held_within, else 0
            # We don’t have the candidate list here, just its size; simplest is:
            #  - make a boolean mask over [0..n_genes-1], then drop cvpos’s within-task indices
            mask_pos = np.zeros(n_genes, dtype=bool)
            mask_pos[held_within] = True
            # remove training positives of this task
            keep = np.ones(n_genes, dtype=bool)
            kept_within = (np.setdiff1d(np.arange(n_genes),
                                        (np.unique(positives % n_genes)
                                         if n_task == 1 else (cvpos % n_genes)),
                                        assume_unique=False))
            # alignment: scores correspond exactly to candidates (genes not in cvpos for this task)
            y = mask_pos[kept_within].astype(int)
            if np.unique(y).size < 2:
                # AUC undefined if only one class; skip this fold
                continue
            aucs.append(roc_auc_score(y, scores))
        if not aucs:
            return 1e9
        auc = float(np.mean(aucs))
        meanrank = (n_genes - n_spec) * (1.0 - auc)
        return meanrank

    perf = np.array([cv_performance(c) for c in cost_list], dtype=float)
    best_idx = int(np.argmin(perf))
    best_C = float(cost_list[best_idx])

    scores = lotus_svm(X, positives, best_C, files, K_sim, task, weight)
    return scores
