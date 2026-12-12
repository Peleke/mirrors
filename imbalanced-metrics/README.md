# imbalanced-metrics: scores, thresholds, and the metric that fits the objective

Episode: pending · Issue: pending

The written version of the video *Scores & Decisions: Turning Chances Into Choices*. It reads one binary classifier on an
imbalanced test set: a random forest that predicts which bank customers will subscribe to a term deposit. Every number
below is printed by `metrics.py` from the model's saved test-set scores.

```sh
git clone <this repo> mirrors
cd mirrors/imbalanced-metrics
uv run metrics.py
```

`uv run pytest` checks every printed value against `data/expected_values.json`, the values the video's figures were
built from, to within 1e-9.

## Data and scores

- **Dataset:** UCI Bank Marketing, `bank-full.csv` (Moro, Cortez & Rita, 2014), licensed CC BY 4.0:
  <https://archive.ics.uci.edu/dataset/222/bank+marketing>. One row per customer; the label is whether they subscribed.
- **Split:** 80/20 train/test, stratified on the label, `random_state=21`. The `duration` column (length of the call) is
  dropped, because it is only known after the call ends.
- **Scores:** `data/rf_scores.npz` holds `y_test` (the 9,043 test labels) and `rf_prob` (the forest's probability of
  "yes" for each test customer). It also holds scores from two other models that this folder doesn't use.
- The scores come from a random forest trained on the training 80% of that split. The training code isn't included in
  this folder; `metrics.py` starts from the saved scores.

## Where we start: 88 percent for knowing nothing

The test set has 9,043 customers, and 1,058 of them subscribed. A model that answers "no" for everyone is right about
all 7,985 who didn't, so its accuracy is 0.8830. It finds none of the subscribers.

![An always-no model on a sample of test customers](figures/05-always-no.png)
*An always-"no" model on a sample of test customers: right on every non-subscriber, wrong on every subscriber.*

Accuracy rewards that model, so we need other metrics. To choose one, start from what a classifier actually outputs.

## A score is not a call

A classifier usually returns a score, not a yes or a no. In sklearn, `predict_proba` gives each customer a probability
of "yes". A score of 0.69 says the customer is fairly likely to subscribe. It doesn't say whether the bank should call.

To get a decision we pick a **threshold**, τ. Every customer scoring at or above τ is flagged, and the bank calls them;
the rest are left alone. The default threshold is 0.5.

![Two test customers on the score strip at threshold 0.5](figures/01-two-customers.png)
*Two real test customers at τ = 0.5: a score of 0.69 becomes a call (they subscribed), a score of 0.06 becomes no call (they didn't).*

The first is a 66-year-old manager with an average balance of €2,149 who said yes to the bank's previous campaign. The
second is a 45-year-old technician with a housing loan, an average balance of €1,003, and no previous contact.

## Two report cards

A model now gives us two things to grade, and they answer different questions.

- **The scores** say how well the model orders customers, likeliest first. **Ranking metrics** (AUROC, average
  precision) are computed from scores. They never pick a threshold, so moving τ can't change them.
- **The decisions** say how well one threshold splits customers into calls and non-calls. **Threshold metrics**
  (precision, recall, F1) are computed from decisions. Move τ and every count changes.

Both families take the same input: an array with one number per customer. sklearn can't tell scores from decisions, so
a mix-up raises no error.

```python
roc_auc_score(y_test, y_prob)                        # 0.7875  scores: correct
roc_auc_score(y_test, (y_prob >= 0.5).astype(int))   # 0.5939  decisions: wrong input, no warning
```

Same model, and the wrong number looks reasonable. Accuracy failed the same way: 0.8830 for a model that learned
nothing, with no error. Nothing type-checks a metric choice, so two habits do the checking: know the property you're
measuring, and don't pick a metric that hides failure on the minority class.

## Four ways to land: the confusion matrix

Fix τ, and every customer lands in one of four boxes:

| | flagged (called) | not flagged |
|---|---|---|
| **said yes** | true positive, **TP** | false negative, **FN** (a miss) |
| **said no** | false positive, **FP** (a false alarm) | true negative, **TN** |

![Confusion matrix at threshold 0.5](figures/02-confusion-matrix.png)
*The confusion matrix at τ = 0.5: 7,869 TN, 116 FP, 844 FN, 214 TP.*

The four boxes cover every customer, so every threshold metric is a ratio of them.

- **Precision** = TP / (TP + FP): the share of flagged customers who said yes. It matters when every call costs
  something, for example when an outside call centre is paid per call.
- **Recall** = TP / (TP + FN): the share of customers who said yes that we flagged. It matters when a miss is
  expensive, for example when one new account is worth far more than the calls it takes to find it.
- **F1** = 2PR / (P + R), the harmonic mean of the two. It is for when both errors matter and there is no cost
  estimate.

![Precision, recall and F1 formulas beside the matrix](figures/03-precision-recall-f1.png)
*Precision, recall and F1 written in confusion-matrix terms, beside the τ = 0.5 matrix.*

True negatives appear in none of the three.

## The silent majority

Leaving TN out changes which threshold looks best. Here is the same model at two thresholds:

| τ | TP | FP | FN | TN | accuracy | recall |
|---|---|---|---|---|---|---|
| 0.5 | 214 | 116 | 844 | 7,869 | 0.8938 | 0.2023 |
| 0.18 | 545 | 640 | 513 | 7,345 | 0.8725 | 0.5151 |

Lowering τ to 0.18 drops accuracy from 0.8938 to 0.8725 and finds 331 more subscribers. Judged by accuracy, you'd keep the
setting that misses them.

![Confusion matrix and metrics at threshold 0.18](figures/04-threshold-018.png)
*At τ = 0.18 accuracy drops from 0.8938 to 0.8725 while subscribers found rise from 214 to 545.*

The value 0.18 is illustrative. The model's own threshold was tuned on training folds (see the last section) and
isn't reproduced here.

Now keep the model fixed and double the number of customers who said no. TN becomes 15,738 and FP becomes 232.
Accuracy at 0.5 climbs to 0.9368, and recall stays at 0.2023. Accuracy was mostly counting true negatives, the box the
threshold metrics leave out.

## The base rate: prevalence

**Prevalence** is the share of the positive class: (TP + FN) / N. Here it is 1,058 / 9,043 = 0.1170. It is what
accuracy was leaning on: an always-"no" model scores 1 − prevalence = 0.8830. Every metric from here on either ignores
prevalence or depends on it.

## The rare class still bites

Dropping true negatives fixes accuracy's blind spot, but prevalence still shapes each threshold metric differently.

- **Recall** only looks at customers who said yes, so prevalence doesn't move it directly. With few yeses it rests on a
  small count (1,058 here) and is noisy.
- **Precision** falls as yeses get rarer, even when the model ranks just as well, because a bigger "no" class supplies
  more false alarms. In terms of rates, precision = TPR·π / (TPR·π + FPR·(1 − π)), where π is prevalence.
- **F1** weighs a miss and a false alarm equally. That is rarely the real trade.

The two ranking metrics handle prevalence in opposite ways.

## AUROC: pick a yes, pick a no

The **ROC curve** plots the true positive rate, TPR = TP / (TP + FN), against the false positive rate,
FPR = FP / (FP + TN), as τ sweeps from the top score to the bottom. **AUROC** is the area under it. The area has a
simpler reading: pick one random customer who said yes and one who said no; AUROC is the probability that the yes gets
the higher score (ties count half).

Five customers make it concrete. Two said yes, scored 0.9 and 0.3. Three said no, scored 0.7, 0.4 and 0.1. That is six
yes-no pairs. The 0.9 beats all three noes; the 0.3 beats only the 0.1. The yes wins 4 of 6, and
`roc_auc_score` returns 0.6667.

![The five-customer AUROC example](figures/06-auroc-pairs.png)
*Each yes against each no: the yes scores higher in 4 of 6 pairs, so AUROC = 0.6667.*

On the real test set, 200,000 random yes-no pairs (seed 0) give the yes the higher score 0.7865 of the time;
`roc_auc_score` returns 0.7875. A guesser wins half its pairs, so it scores 0.5 at any prevalence. AUROC ignores
prevalence.

The catch is the denominator of FPR: the "no" class, which is large. At τ = 0.18 the model raises 640 false alarms
against 545 hits, and FPR is 640 / 7,985 = 0.0802.

![False positive rate at threshold 0.18](figures/07-fpr-018.png)
*At τ = 0.18 false alarms (640) outnumber hits (545), yet FPR is only 0.0802 because it divides by 7,985 noes.*

## Average precision: walk down the list

**Average precision** (AP) is sklearn's summary of the precision-recall curve: AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ, the precision
at each threshold weighted by how much recall it adds. It has a walk-down reading. Rank customers by score, walk down
the list, write down the precision so far every time you reach a yes, and average those numbers.

With the same five customers: 0.9 is a yes, precision 1/1. Then 0.7 and 0.4, both noes. Then 0.3, a yes: 2 yeses in 4
customers, precision 0.5. The average of 1 and 0.5 is 0.75, and `average_precision_score` returns 0.75.

On the test set the walk gives 0.4369 and `average_precision_score` gives 0.4364. The gap comes from ties: 3,879
scores repeat an earlier score, and sklearn treats each block of tied scores as one threshold, where the walk takes
them one at a time.

A guesser's yeses land at random places in the list, so the precision at each one hovers around the share of yeses
overall. **A guesser's AP is the prevalence, 0.1170, and that is the floor to read AP against.** On its own 0.4364
reads low; divided by prevalence it is 3.73 times what guessing gets.

![Precision-recall curve against the guesser line](figures/08-ap-vs-prevalence.png)
*The model's precision-recall curve against a guesser's flat line at prevalence (0.12); AP / prevalence = 3.73.*

AP describes the whole ranked list. A bank with a fixed budget calls the top k. With k = 1,000:

- **precision@k**: 489 of the top 1,000 subscribed, so precision@1000 = 0.4890.
- **recall@k**: those 489 are 0.4622 of the 1,058 subscribers.
- A guesser expects 117.0 subscribers in 1,000 calls; the model finds 4.18 times as many.

## Metric definitions

Counts are from the confusion matrix (N = TP + FP + FN + TN = 9,043). Prevalence and the ranking metrics don't depend
on τ, so both value columns match for them.

| metric | formula | what it answers | τ = 0.5 | τ = 0.18 | use it when |
|---|---|---|---|---|---|
| prevalence (π) | (TP + FN) / N | What share of customers said yes? | 0.1170 | 0.1170 | always: report it next to precision and AP |
| accuracy | (TP + TN) / N | What share of calls and non-calls were right? | 0.8938 | 0.8725 | classes are close to balanced and both errors cost the same |
| precision | TP / (TP + FP) | Of the customers we flagged, how many said yes? | 0.6485 | 0.4599 | each false alarm (wasted call) is expensive |
| recall (TPR) | TP / (TP + FN) | Of the customers who said yes, how many did we flag? | 0.2023 | 0.5151 | each miss is expensive |
| F1 | 2TP / (2TP + FP + FN) | Harmonic mean of precision and recall | 0.3084 | 0.4860 | both errors matter and there is no cost estimate |
| specificity (TNR) | TN / (TN + FP) | Of the customers who said no, how many did we leave alone? | 0.9855 | 0.9198 | the cost of bothering a "no" customer matters |
| false positive rate | FP / (FP + TN) = 1 − specificity | Of the customers who said no, how many did we flag? | 0.0145 | 0.0802 | reading a ROC curve; small even when false alarms outnumber hits |
| AUROC | area under TPR vs FPR; P(s_yes > s_no) | How often does a random yes outscore a random no? | 0.7875 | 0.7875 | separation overall; guesser 0.5 at any prevalence |
| average precision | Σₙ (Rₙ − Rₙ₋₁) Pₙ | Averaged over the yeses, what share of the list down to each yes is yes? | 0.4364 | 0.4364 | comparing models whose list is worked top-down; read against π |
| precision@k | yeses in top k / k | Of the k highest-scored customers, how many said yes? | 0.4890 (k = 1,000) | 0.4890 | a fixed call budget k |
| recall@k | yeses in top k / (TP + FN) | Of all the yeses, how many are in the top k? | 0.4622 (k = 1,000) | 0.4622 | a fixed budget, measured by coverage |

## Choosing the metric from the objective

Different metrics measure different concerns, and none is right in general. State the objective first, then pick the
metric that measures it.

![Objectives mapped to metrics](figures/09-objective-to-metric.png)
*Objective to metric: don't miss subscribers → recall; a wasted call is expensive → precision; work the list top-down → AP, read against prevalence; separate yeses from noes overall → AUROC.*

For this bank, a false alarm costs one call and a miss costs a customer who would have opened an account, so a missed
subscriber costs more than a wasted call. That points at average precision for comparing models, and at a lower
threshold for deciding whom to call.

The right metric isn't always in a textbook. An AI coach, for example, might need a yes-or-no check that it never gives
medical advice its license doesn't allow. ARENA's [3.1] Intro to Evals calls this the first, and hardest, step of real
eval research: working out what to measure and how to measure it.

## The deferred fix: a cost-based scorer

The model behind these scores chose its hyperparameters by average precision, then tuned its threshold on training
folds with `TunedThresholdClassifierCV(scoring="f1")`. F1 weighs a miss and a false alarm equally, and in this problem
they aren't equal.

![Model selection by AP, threshold tuned by F1, cost-based scorer deferred](figures/10-cost-based-scorer.png)
*Hyperparameters selected on average precision, the threshold tuned on F1 ("both errors weigh the same"), and the cost-based scorer marked as later.*

The correct scorer weights each FN and each FP by its cost and is passed to `TunedThresholdClassifierCV` through
`make_scorer`, as in sklearn's
[cost-sensitive learning example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html).
It needs a cost per call and a value per account, which this example doesn't have, so it is deferred.

## What you can do now

- Keep scores and decisions apart: ranking metrics take `predict_proba` output, threshold metrics take the 0/1 calls.
- Write down the confusion matrix at your threshold before computing any ratio from it.
- Report prevalence next to precision and average precision.
- Name the objective, then choose the metric; use a cost-based scorer once the costs are known.

## Expected output

`uv run metrics.py`, trimmed:

```text
== test set ==
customers      9043
said yes       1058
said no        7985
prevalence     0.1170
always-no acc  0.8830  (recall 0)

== confusion matrix at tau = 0.5 ==
               pred no   pred yes
  true no     TN  7869   FP   116
  true yes    FN   844   TP   214

== confusion matrix at tau = 0.18 ==
               pred no   pred yes
  true no     TN  7345   FP   640
  true yes    FN   513   TP   545

== threshold metrics ==
             tau=0.5  tau=0.18
accuracy      0.8938    0.8725
precision     0.6485    0.4599
recall        0.2023    0.5151
f1            0.3084    0.4860
fpr           0.0145    0.0802
specificity   0.9855    0.9198
subscribers found by lowering tau: +331
accuracy at 0.5 with the no class doubled: 0.9368 (recall unchanged)

== ranking metrics (from scores) ==
AUROC                         0.7875
AUROC on 0/1 decisions        0.5939  <- wrong input, no error
P(yes outscores no), 200,000 random pairs: 0.7865
average precision             0.4364
AP / prevalence               3.73
walk-down AP, ties one by one 0.4369  (3879 tied scores)

== top-1000 call list ==
subscribers found   489
precision@1000      0.4890
recall@1000         0.4622
a guesser finds     117.0  (model finds 4.18x as many)

== five-customer example ==
AUROC 0.6667   AP 0.7500
```

## Files

| path | what it is |
|---|---|
| `metrics.py` | computes and prints every number above from the saved scores |
| `tests/test_metrics.py` | checks each printed value against `data/expected_values.json` (1e-9) and the scores file's SHA-256 |
| `data/rf_scores.npz` | test labels and random-forest scores |
| `data/expected_values.json` | the values the video's figures were built from |
| `figures/` | stills from the video |

## How this was made

This README, `metrics.py` and the tests were drafted with AI assistance from the video's script and edited by the
author. The figures are stills from the video. The model, the analysis and the metric choices are the author's.
