"""Every number in this folder's README, computed from one model's test-set scores.

Input: data/rf_scores.npz
  y_test   true labels for the 9,043 test customers (1 = subscribed)
  rf_prob  a random forest's predicted probability of "yes" for each of them

Run: uv run metrics.py
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

HERE = Path(__file__).parent
SCORES = HERE / "data" / "rf_scores.npz"

TAU_DEFAULT = 0.5  # the default threshold
TAU_LOW = 0.18  # an illustrative lower threshold
K = 1000  # call budget for precision@k and recall@k
PAIRS = 200_000  # random yes/no pairs for the AUROC check
TOY_Y = [1, 0, 0, 1, 0]  # five-customer example
TOY_S = [0.9, 0.7, 0.4, 0.3, 0.1]


def load():
    d = np.load(SCORES)
    return d["y_test"], d["rf_prob"]


def counts(y, p, tau):
    """Confusion-matrix counts when every score >= tau is flagged."""
    tn, fp, fn, tp = confusion_matrix(y, (p >= tau).astype(int), labels=[0, 1]).ravel()
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def threshold_metrics(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return dict(
        flagged=tp + fp,
        accuracy=(tp + tn) / n,
        precision=precision,
        recall=recall,
        f1=2 * tp / (2 * tp + fp + fn),  # = 2PR / (P + R)
        fpr=fp / (fp + tn),
        specificity=tn / (fp + tn),
    )


def pair_shares(pos, neg):
    """Exact shares of (yes, no) pairs where the yes scores higher, and where the two scores tie."""
    neg_sorted = np.sort(neg)
    below = np.searchsorted(neg_sorted, pos, side="left")  # noes scoring lower than each yes
    at_or_below = np.searchsorted(neg_sorted, pos, side="right")
    pairs = len(pos) * len(neg)
    return dict(
        pair_strict_win_share=float(below.sum() / pairs),
        pair_tie_share=float((at_or_below - below).sum() / pairs),
    )


def found_in_top_k(ranked_labels, ranked_scores, k):
    """Yeses among the k highest scores. Fails if a tie straddles rank k, since the top k would then be ambiguous."""
    if k < len(ranked_scores) and ranked_scores[k - 1] == ranked_scores[k]:
        raise ValueError(f"a tie straddles rank {k}: the top-{k} list is not well defined")
    return int(ranked_labels[:k].sum())


def compute():
    y, p = load()
    n, n_yes = len(y), int(y.sum())
    v = dict(n=n, n_yes=n_yes, n_no=n - n_yes, prevalence=n_yes / n, always_no_accuracy=(n - n_yes) / n)

    for tau, tag in ((TAU_DEFAULT, "050"), (TAU_LOW, "018")):
        c = counts(y, p, tau)
        m = threshold_metrics(c)
        for key, val in {**c, **m}.items():
            v[f"{key}_{tag}"] = val
    v["extra_found_018"] = v["tp_018"] - v["tp_050"]

    # Same model, twice as many "no" customers: TN and FP double, TP and FN stay.
    tp, fp, fn, tn = (v[f"{k}_050"] for k in ("tp", "fp", "fn", "tn"))
    v["accuracy_050_no_class_doubled"] = (tp + 2 * tn) / (tp + fn + 2 * (fp + tn))

    # Ranking metrics read the scores. Handing them the 0/1 decisions is the mistake to avoid.
    v["auroc"] = roc_auc_score(y, p)
    v["average_precision"] = average_precision_score(y, p)
    v["auroc_on_decisions_050"] = roc_auc_score(y, (p >= TAU_DEFAULT).astype(int))
    v["ap_over_prevalence"] = v["average_precision"] / v["prevalence"]

    # AUROC as a probability: draw random (yes, no) pairs, count how often the yes scores higher.
    rng = np.random.default_rng(0)
    pos, neg = p[y == 1], p[y == 0]
    i = rng.integers(0, len(pos), PAIRS)
    j = rng.integers(0, len(neg), PAIRS)
    v["pair_sample_rate"] = float((pos[i] > neg[j]).mean())  # counts strict wins only

    # The same probability over every (yes, no) pair, split into strict wins and ties.
    # AUROC = strict-win share + half the tie share.
    v.update(pair_shares(pos, neg))

    # Average precision as a walk: rank by score, note precision at each yes, average.
    order = np.argsort(-p, kind="stable")
    ranked = y[order]
    precision_so_far = np.cumsum(ranked) / np.arange(1, n + 1)
    v["walk_ap_ungrouped"] = float(precision_so_far[ranked == 1].mean())
    v["tied_scores"] = int(n - len(np.unique(p)))

    # The top-k call list.
    found = found_in_top_k(ranked, p[order], K)
    v.update(
        k=K,
        found_at_k=found,
        precision_at_k=found / K,
        recall_at_k=found / n_yes,
        guesser_found_at_k=v["prevalence"] * K,
        found_at_k_over_guesser=found / (v["prevalence"] * K),
    )

    v["toy_auroc"] = roc_auc_score(TOY_Y, TOY_S)
    v["toy_ap"] = average_precision_score(TOY_Y, TOY_S)
    return v


def main():
    v = compute()
    print("== test set ==")
    print(f"customers      {v['n']}")
    print(f"said yes       {v['n_yes']}")
    print(f"said no        {v['n_no']}")
    print(f"prevalence     {v['prevalence']:.4f}")
    print(f"always-no acc  {v['always_no_accuracy']:.4f}  (recall 0)")

    for tag, tau in (("050", TAU_DEFAULT), ("018", TAU_LOW)):
        print(f"\n== confusion matrix at tau = {tau} ==")
        print("               pred no   pred yes")
        print(f"  true no     TN {v['tn_' + tag]:5d}   FP {v['fp_' + tag]:5d}")
        print(f"  true yes    FN {v['fn_' + tag]:5d}   TP {v['tp_' + tag]:5d}")
        print(f"  flagged (TP + FP): {v['flagged_' + tag]}")

    rows = ["accuracy", "precision", "recall", "f1", "fpr", "specificity"]
    cols = [(f"tau={tau}", tag) for tag, tau in (("050", TAU_DEFAULT), ("018", TAU_LOW))]
    pad = max(len(r) for r in rows)
    print("\n== threshold metrics ==")
    print(" " * pad + "".join(f"  {head:>6}" for head, _ in cols))
    for r in rows:
        print(f"{r:<{pad}}" + "".join(f"  {v[f'{r}_{tag}']:>{max(len(head), 6)}.4f}" for head, tag in cols))
    print(f"subscribers found by lowering tau: +{v['extra_found_018']}")
    print(f"accuracy at 0.5 with the no class doubled: {v['accuracy_050_no_class_doubled']:.4f} (recall unchanged)")

    print("\n== ranking metrics (from scores) ==")
    print(f"AUROC                         {v['auroc']:.4f}")
    print(f"AUROC on 0/1 decisions        {v['auroc_on_decisions_050']:.4f}  <- wrong input, no error")
    print(f"P(yes outscores no), {PAIRS:,} random pairs: {v['pair_sample_rate']:.4f}  (strict wins only)")
    print(f"all pairs: strict wins {v['pair_strict_win_share']:.4f}, ties {v['pair_tie_share']:.4f}")
    print(f"average precision             {v['average_precision']:.4f}")
    print(f"AP / prevalence               {v['ap_over_prevalence']:.2f}")
    print(f"walk-down AP, ties one by one {v['walk_ap_ungrouped']:.4f}  ({v['tied_scores']} tied scores)")

    print(f"\n== top-{v['k']} call list ==")
    print(f"subscribers found   {v['found_at_k']}")
    print(f"precision@{v['k']}      {v['precision_at_k']:.4f}")
    print(f"recall@{v['k']}         {v['recall_at_k']:.4f}")
    print(f"a guesser finds     {v['guesser_found_at_k']:.1f}  (model finds {v['found_at_k_over_guesser']:.2f}x as many)")

    print("\n== five-customer example ==")
    print(f"AUROC {v['toy_auroc']:.4f}   AP {v['toy_ap']:.4f}")


if __name__ == "__main__":
    main()
