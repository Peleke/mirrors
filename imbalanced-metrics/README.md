# Pick a Metric for an Imbalanced Classifier in scikit-learn

<!-- ASSET id=c2-thumb kind=image path=figures/thumb-c2.png source=thumbnail links-to=c2-episode -->
[Repo README](../README.md) · [Glossary](../glossary/classification-metrics.md) · Video: [Part 2](https://www.youtube.com/watch?v=eY2Zn6ejakI) · [Part 1](https://www.youtube.com/watch?v=GFzDvCZvspY)

Class imbalance means one outcome is much rarer than the other. Here, about 12% of a bank's customers subscribe to a term deposit, so a model that answers "no" for everyone scores 88% accuracy and finds none of them.

Say you work at that bank, and your holiday bonus depends on sign-ups. You train a random forest, it scores 89% accuracy, and you start dialing. The model that says "no" to everyone scores 88%, and it has never sold a thing. If accuracy is all you've got, good luck telling them apart.

By the end, you can answer the question your boss will ask: *"We can afford 1,000 calls. Who do we call, and how do you know the list is any good?"*

(We made up the bonus and the budget. The customers are real.)

We measure that forest on its saved test-set scores and work out which numbers catch the failure. Along the way, we'll:
- Turn scores into calls with a threshold
- Read the confusion matrix, precision, recall and F1
- Compare AUROC, which ignores prevalence, with average precision, which is read against it
- Choose the metric from the objective

This is the written version of Part 2 of *Evals and Experiments*, ["Choosing a Metric for Imbalanced Classification"](https://www.youtube.com/watch?v=eY2Zn6ejakI). Part 1, ["88% Accuracy From a Model That Always Says No"](https://www.youtube.com/watch?v=GFzDvCZvspY), explores the data. Every number below is printed by `metrics.py`:

```sh
git clone https://github.com/Peleke/mirrors.git
cd mirrors/imbalanced-metrics
uv run metrics.py
uv run pytest
```

> [!TIP]
> `uv run pytest` checks the printed values against `data/expected_values.json`, the values the video's figures were
> built from, to within 1e-9. The dataset, the split and the scores file are described in
> [Data and Scores](#data-and-scores).

## Where We Start: 88 Percent for Knowing Nothing

The test set has 9,043 customers, and 1,058 of them subscribed. A model that answers "no" for everyone is right about
all 7,985 who didn't. Its accuracy, the share of customers it gets right, is 0.8830 (88%). It finds none of the
subscribers. No subscribers, no bonus.

The share of customers who said yes, 1,058 / 9,043 = 0.1170, is called **prevalence**. The always-"no" model scores
1 − prevalence = 0.8830, so the rarer the yeses, the better knowing nothing looks.

![An always-no model on a sample of test customers](figures/05-always-no.png)
*An always-"no" model on a sample of test customers: right on every non-subscriber, wrong on every subscriber.*

Our trained forest scores 0.8938. That's about one percentage point better than a model that has never looked
at a customer.

Accuracy rewards the wrong model, so we need other metrics. To choose one, start from what a classifier outputs.

## A Score Is Not a Call

A classifier usually returns a score between 0 and 1 for each customer. In scikit-learn (sklearn), `predict_proba`
gives each customer a probability of "yes". A score of 0.69 says the customer is fairly likely to subscribe. It doesn't
say whether the bank should call.

To get a decision we pick a **threshold**, τ. Every customer scoring at or above τ is flagged, and the bank calls them;
the rest are left alone. The default threshold is 0.5.

![Two test customers on the score strip at threshold 0.5](figures/01-two-customers.png)
*Two real test customers at τ = 0.5: a score of 0.69 becomes a call (they subscribed), a score of 0.06 becomes no call (they didn't).*

The first is a 66-year-old manager with an average balance of €2,149 who said yes to the bank's previous campaign
(`poutcome` = success in the figure). The second is a 45-year-old technician with an average balance of €1,003 whom
the bank had never contacted before (`pdays` = −1). Both have a housing loan. Remember them; they'll be back.

## Two Report Cards

Our 66-year-old now comes with two things attached: a score (0.69) and a call (yes). So does every other customer. We can
grade either one, and they answer different questions.

- **The scores** say how well the model orders customers, likeliest first. **Ranking metrics**, such as AUROC and
  average precision (both explained below), are computed from scores. They never pick a threshold, so moving τ can't
  change them.
- **The decisions** say how well one threshold splits customers into calls and non-calls. **Threshold metrics**, such
  as precision, recall and F1 (defined in the next section), are computed from decisions. Move τ and every count
  changes.

Both families take the same input: an array with one number per customer. sklearn can't tell scores from decisions, so
a mix-up raises no error.

```python
roc_auc_score(y_test, rf_prob)                        # 0.7875  scores: correct
roc_auc_score(y_test, (rf_prob >= 0.5).astype(int))   # 0.5939  decisions: wrong input, no warning
```

On AUROC's scale, 0.5 is what random guessing scores and 1 is a perfect ranking. Same model, and the wrong number
looks plausible. Accuracy failed the same way: 0.8830 for a model that learned nothing, with no error. There's no
compiler here, so two habits do the checking: know the property you're measuring, and don't pick a metric that hides
failure on the rare yeses.

## Four Ways to Land: The Confusion Matrix

Fix τ, and every customer lands in one of four boxes:

| | flagged (called) | not flagged |
|---|---|---|
| **said yes** | true positive, **TP** | false negative, **FN** (a miss) |
| **said no** | false positive, **FP** (a false alarm) | true negative, **TN** |

![Confusion matrix at threshold 0.5](figures/02-confusion-matrix.png)
*The confusion matrix at τ = 0.5: 7,869 TN, 116 FP, 844 FN, 214 TP.*

Our 66-year-old is one of the 214 true positives, and our technician is one of the 7,869 true negatives. The expensive box
is the 844: customers who said yes, and whom the model skips at this threshold.

The four boxes cover every customer, so every threshold metric is a ratio of them.

- **Precision** = TP / (TP + FP): the share of flagged customers who said yes. It matters when every call costs
  something, for example when an outside call centre is paid per call.
- **Recall** = TP / (TP + FN): the share of customers who said yes that we flagged. It matters when a miss is
  expensive, for example when one new account is worth far more than the calls it takes to find it.
- **F1** = 2PR / (P + R), a single score that is high only when precision and recall are both high. It is for when
  both errors matter and there is no cost estimate.

![Precision, recall and F1 formulas beside the matrix](figures/03-precision-recall-f1.png)
*Precision, recall and F1 written in confusion-matrix terms, beside the τ = 0.5 matrix.*

## The Silent Majority

None of the three uses true negatives. Leaving them out changes which threshold looks best. Here is the same model at
two thresholds:

| τ | TP | FP | FN | TN | accuracy | recall |
|---|---|---|---|---|---|---|
| 0.5 | 214 | 116 | 844 | 7,869 | 0.8938 | 0.2023 |
| 0.18 | 545 | 640 | 513 | 7,345 | 0.8725 | 0.5151 |

Lowering τ to 0.18 drops accuracy from 0.8938 to 0.8725 and finds 331 more subscribers. Judged by accuracy, you'd keep
the setting that misses them. Judged by recall, you get your bonus. We chose 0.18 for illustration; it is not the
model's tuned threshold.

![Confusion matrix and metrics at threshold 0.18](figures/04-threshold-018.png)
*At τ = 0.18 accuracy drops from 0.8938 to 0.8725 while subscribers found rise from 214 to 545. The "−331 subscribers" chip under the struck-out default row counts the subscribers τ = 0.5 misses that τ = 0.18 finds.*

Now imagine each customer who said no appeared twice, with the same score. TN becomes 15,738 and FP becomes 232.
Accuracy at 0.5 climbs to 0.9368, and recall stays at 0.2023. Accuracy was mostly counting true negatives, the box the
threshold metrics leave out.

## The Rare Class Still Bites

Prevalence (0.1170 here) is what accuracy was leaning on. Dropping true negatives fixes accuracy's blind spot, but
prevalence still shapes each threshold metric differently.

- **Recall** only looks at customers who said yes, so prevalence doesn't move it directly. With few yeses it rests on a
  small count (1,058 here) and is noisy.
- **Precision** falls as yeses get rarer, even when the model ranks just as well, because a bigger "no" class supplies
  more false alarms.
- **F1** weighs a miss and a false alarm equally. That is rarely the real trade.

The two ranking metrics handle prevalence in opposite ways. We'll start with the one that ignores it.

## AUROC: Pick a Yes, Pick a No

Pick one random customer who said yes and one who said no. **AUROC** is the probability that the yes gets the higher
score, with a tie counted as half a win. Our 66-year-old (0.69) and our technician (0.06) are one such pair, and the yes wins.

Five customers make it concrete. Two said yes, scored 0.9 and 0.3. Three said no, scored 0.7, 0.4 and 0.1. That is six
yes-no pairs. The 0.9 beats all three noes; the 0.3 beats only the 0.1. The yes wins 4 of 6, and `roc_auc_score`
returns 0.6667.

![The five-customer AUROC example](figures/06-auroc-pairs.png)
*Each yes against each no: the yes scores higher in 4 of 6 pairs, so AUROC = 0.6667.*

That probability is also the area under a curve, the **ROC curve**, which plots the true positive rate,
TPR = TP / (TP + FN) (the same as recall), against the false positive rate, FPR = FP / (FP + TN), as τ sweeps from the
top score to the bottom. AUROC is short for "area under the ROC curve".

On the real test set we drew 200,000 random yes-no pairs (seed 0), and the yes scored higher in 0.7865 of them. The
sampler counts strict wins only, so it lands near the exact strict-win rate over all pairs, 0.7860. Ties are 0.0029 of
all pairs; adding half of that gives 0.7875, which is what `roc_auc_score` returns.

A guesser, a model that hands out random scores, wins about half its pairs, so it scores 0.5 at any prevalence. AUROC
ignores prevalence.

FPR divides by the whole "no" class, which is large. At τ = 0.18 the model raises 640 false alarms against 545 hits, so
more than half its calls are wasted, yet FPR is only 640 / 7,985 = 0.0802. That is how AUROC can look healthy on data
with few yeses while most calls are wasted.

![False positive rate at threshold 0.18](figures/07-fpr-018.png)
*At τ = 0.18 false alarms (640) outnumber hits (545), yet FPR is only 0.0802 because it divides by 7,985 noes.*

Precision has no such cushion. Written with these two rates and prevalence π, precision =
TPR·π / (TPR·π + FPR·(1 − π)). Hold TPR and FPR fixed and lower π, and precision falls.

## Average Precision: Walk Down the List

AUROC grades every pair in the test set, including the ones at the bottom of the list that nobody will ever call. You
have 1,000 calls, and they all go to the top. We need a metric that cares what's up there.

**Average precision** (AP) has a walk-down reading: rank customers by score, walk down the list, write down the
precision so far each time you reach a yes, and average those numbers.

With the same five customers: 0.9 is a yes, precision 1/1. Then 0.7 and 0.4, both noes. Then 0.3, a yes: 2 yeses in 4
customers, precision 0.5. The average of 1 and 0.5 is 0.75, and `average_precision_score` returns 0.75.

sklearn computes it as AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ: the precision Pₙ at each threshold, weighted by the recall it adds,
Rₙ − Rₙ₋₁. That makes AP a summary of the precision-recall curve.

On the test set the walk gives 0.4369 and `average_precision_score` gives 0.4364. The small gap comes from tied scores;
sklearn groups ties, the walk doesn't.

A guesser's yeses land at random places in the list, so the precision at each one hovers around the share of yeses
overall. On its own, 0.4364 reads low; divided by prevalence, it is 3.73 times what guessing gets.

> [!IMPORTANT]
> A guesser's AP is about the prevalence, 0.1170, and that is the baseline to read AP against.

![Precision-recall curve against the guesser line](figures/08-ap-vs-prevalence.png)
*The model's precision-recall curve against a guesser's flat line at prevalence (0.12); AP / prevalence = 3.73.*

AP describes the whole ranked list. A bank with a fixed budget calls the top k customers, and yours can afford
k = 1,000:

- **precision@k**: 489 of the top 1,000 subscribed, so precision@1000 = 0.4890.
- **recall@k**: those 489 are 0.4622 of the 1,058 subscribers.
- A guesser expects 117.0 subscribers in 1,000 calls; the model finds 4.18 times as many.

Same phone, same 1,000 calls: 489 subscribers on the list, where guessing gets you 117.

## Choosing the Metric From the Objective

State the objective first, then pick the metric that measures it.

- Don't miss subscribers: recall.
- A wasted call is expensive: precision.
- Work the list from the top down: average precision, read against prevalence.
- Separate yeses from noes overall: AUROC.

![Objectives mapped to metrics](figures/09-objective-to-metric.png)
*Objective to metric: don't miss subscribers → recall; a wasted call is expensive → precision; work the list top-down → AP, read against prevalence; separate yeses from noes overall → AUROC. The left rail lists the steps of the modelling workflow (CV is cross-validation); this episode covers the Metrics step.*

We don't have the bank's costs, so assume a call costs far less than a new account is worth. Then a missed subscriber
costs more than a wasted call, and recall matters: the bank wants every subscriber its calls can reach. But the call
budget is fixed, so the team works the list from the top down. That is why average precision, read against
prevalence, is the metric for comparing models: it scores the list in the order the team works it. A lower threshold
then decides whom to call: τ = 0.5 flags 330 customers, τ = 0.18 flags 1,185, and a budget of 1,000 sits in between.

So, back to your boss. Who do we call? The top 1,000 on the forest's list. How do we know the list is any good? Its AP is
3.73 times prevalence, and 489 of those 1,000 subscribed. Accuracy never comes up.

The right metric isn't always in a textbook. An AI coach, for example, might need a yes-or-no check that it never gives
medical advice its license doesn't allow. ARENA's [Intro to Evals](https://learn.arena.education/chapter3_llm_evals/01_intro_evals/)
calls this "the first, and hardest, step of *real* eval research: working out what to measure and how to measure it."

## The Deferred Fix: A Cost-Based Scorer

The model behind these scores chose its settings (hyperparameters) by average precision, then picked its threshold by
F1, using cross-validation on the training data (`TunedThresholdClassifierCV(scoring="f1")`). F1 gives a miss and a
false alarm the same weight; under the cost assumption above, they don't cost the same.

![Model selection by AP, threshold tuned by F1, cost-based scorer deferred](figures/10-cost-based-scorer.png)
*Hyperparameters selected on average precision, the threshold tuned on F1 ("both errors weigh the same"); a cost-based scorer would weigh each error by its cost.*

The correct scorer weights each FN and each FP by its cost and is passed to `TunedThresholdClassifierCV` through
`make_scorer`, as in sklearn's
[cost-sensitive learning example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html).
It needs a cost per call and a value per account, which this example doesn't have, so it is deferred.

## What You Can Do Now

- Keep scores and decisions apart: ranking metrics take `predict_proba` output, threshold metrics take the 0/1 calls.
- Write down the confusion matrix at your threshold before computing any ratio from it.
- Report prevalence next to precision and average precision.
- Name the objective, then choose the metric; use a cost-based scorer once the costs are known.

Part of *Evals and Experiments*.
<!-- ASSET id=c2-next-part kind=link source=youtube -->
Next part: the yardstick every model has to beat, a baseline that knows nothing. Link added at publish.

## Metric Values

Definitions and formulas are in the [classification metrics glossary](../glossary/classification-metrics.md). Values are on the
test set (N = 9,043). Prevalence, the ranking metrics and the top-k metrics don't depend on τ, so both columns match for them.

| metric | value at τ = 0.5 | value at τ = 0.18 |
|---|---|---|
| [prevalence (π)](../glossary/classification-metrics.md#prevalence) | 0.1170 | 0.1170 |
| [accuracy](../glossary/classification-metrics.md#accuracy) | 0.8938 | 0.8725 |
| [precision](../glossary/classification-metrics.md#precision) | 0.6485 | 0.4599 |
| [recall (TPR)](../glossary/classification-metrics.md#recall) | 0.2023 | 0.5151 |
| [F1](../glossary/classification-metrics.md#f1) | 0.3084 | 0.4860 |
| [specificity (TNR)](../glossary/classification-metrics.md#specificity) | 0.9855 | 0.9198 |
| [false positive rate](../glossary/classification-metrics.md#false-positive-rate) | 0.0145 | 0.0802 |
| [AUROC](../glossary/classification-metrics.md#auroc) | 0.7875 | 0.7875 |
| [average precision](../glossary/classification-metrics.md#average-precision) | 0.4364 | 0.4364 |
| [precision@k](../glossary/classification-metrics.md#precision-at-k) | 0.4890 (k = 1,000) | 0.4890 |
| [recall@k](../glossary/classification-metrics.md#recall-at-k) | 0.4622 (k = 1,000) | 0.4622 |

## Data and Scores

- **Dataset:** UCI Bank Marketing, `bank-full.csv` (Moro, Cortez & Rita, 2014), licensed CC BY 4.0:
  <https://archive.ics.uci.edu/dataset/222/bank+marketing>. One row per customer; the label is whether they subscribed.
- **Split:** 80/20 train/test, stratified on the label (both halves keep the same share of yeses), `random_state=21`.
- **Dropped column:** `duration`, the length of the call. The dataset page's note on that column says the duration "is
  not known before a call is performed" and that it "should be discarded if the intention is to have a realistic
  predictive model".
- **Scores:** `data/rf_scores.npz` holds `y_test` (the 9,043 test labels) and `rf_prob` (the forest's probability of
  "yes" for each test customer).
- The scores come from a random forest trained on the training 80% of that split. The training code isn't included in
  this folder; `metrics.py` starts from the saved scores.

## Expected Output

Run `uv run metrics.py`. You should see:

```text
== test set ==
customers      9043
said yes       1058
prevalence     0.1170
# snip
AUROC                         0.7875
# snip
average precision             0.4364
```

`uv run pytest` checks the rest.

## Files

| path | what it is |
|---|---|
| `metrics.py` | computes and prints every number above from the saved scores |
| `tests/test_metrics.py` | checks the printed values against `data/expected_values.json` or pinned values (1e-9), the scores file's SHA-256, and AUROC = strict wins + half the ties |
| `data/rf_scores.npz` | test labels and random-forest scores |
| `data/expected_values.json` | the values the video's figures were built from |
| `figures/` | stills from the video |
