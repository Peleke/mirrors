# Classification Metrics

Definitions shared across episodes. Each episode README lists its own values and links here.

Counts come from the confusion matrix: TP, FP, FN, TN, with N = TP + FP + FN + TN. τ is the decision threshold on the score.

## Prevalence

- **Also:** π
- **Formula:** (TP + FN) / N
- **Answers (bank example):** What share of customers said yes?
- **Use it when:** Always: report it next to precision and AP.

## Accuracy

- **Formula:** (TP + TN) / N
- **Answers (bank example):** What share of calls and non-calls were right?
- **Use it when:** Classes are close to balanced and both errors cost the same.

## Precision

- **Formula:** TP / (TP + FP)
- **Answers (bank example):** Of the customers we flagged, how many said yes?
- **Use it when:** Each false alarm (wasted call) is expensive.

## Recall

- **Also:** true positive rate (TPR)
- **Formula:** TP / (TP + FN)
- **Answers (bank example):** Of the customers who said yes, how many did we flag?
- **Use it when:** Each miss is expensive.

## F1

- **Formula:** 2TP / (2TP + FP + FN), same as 2PR / (P + R)
- **Answers (bank example):** Harmonic mean of precision and recall
- **Use it when:** Both errors matter and there is no cost estimate.

## Specificity

- **Also:** true negative rate (TNR)
- **Formula:** TN / (TN + FP)
- **Answers (bank example):** Of the customers who said no, how many did we leave alone?
- **Use it when:** The cost of bothering a "no" customer matters.

## False positive rate

- **Formula:** FP / (FP + TN) = 1 − specificity
- **Answers (bank example):** Of the customers who said no, how many did we flag?
- **Use it when:** Reading a ROC curve; small even when false alarms outnumber hits.

## AUROC

- **Formula:** area under TPR vs FPR; P(s_yes > s_no) + ½·P(s_yes = s_no)
- **Answers (bank example):** How often does a random yes outscore a random no?
- **Use it when:** Separation overall; guesser 0.5 at any prevalence.

## Average precision

- **Formula:** Σₙ (Rₙ − Rₙ₋₁) Pₙ
- **Answers (bank example):** At each yes in the ranked list, what share of customers so far said yes, on average?
- **Use it when:** Comparing models whose list is worked top-down; read against π.

## Precision at k

- **Also:** precision@k
- **Formula:** yeses in top k / k
- **Answers (bank example):** Of the k highest-scored customers, how many said yes?
- **Use it when:** A fixed call budget k.

## Recall at k

- **Also:** recall@k
- **Formula:** yeses in top k / (TP + FN)
- **Answers (bank example):** Of all the yeses, how many are in the top k?
- **Use it when:** A fixed budget, measured by coverage.
