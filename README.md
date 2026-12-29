# Evals and Experiments

An eval is a repeatable test of whether a model does the job you built it for. Without one, you find out from your customers: a supermarket's meal planner [served up a recipe for chlorine gas](https://www.theguardian.com/world/2023/aug/10/pak-n-save-savey-meal-bot-ai-app-malfunction-recipes), and an airline's chatbot [promised a grieving customer a refund](https://en.wikipedia.org/wiki/Moffatt_v._Air_Canada) that the airline then refused to pay.

So you write an eval. Lucky you: now the product can be broken, and so can the eval that's supposed to catch it. There are at least four ways to break an eval:
- **Property**: Measure the wrong thing. The number goes up, and nothing you care about does.
- **Splits**: Let test data leak into training. You look brilliant until launch day.
- **Metric**: Pick one that can't see the rare cases. On our data, a model that only ever says "no" scores 88%.
- **Hypotheses**: Decide what counts as success after you've seen the results. Congratulations on your success.

None of these raises an error.

<p align="center">
  <a href="imbalanced-metrics/README.md"><img src="docs/img/hero.png" alt="A model that answers no for every customer: 14 of 16 correct, both subscribers missed" width="700"></a>
</p>

That's the metric one, in the wild: 14 out of 16 correct, and it missed both of the customers we wanted.

This is the companion repo for *Evals and Experiments*, where we learn to catch all four. We start with a plain old classifier, because it's the cheapest place to make these mistakes. Then, we pivot to LLM evals, where the vocabulary changes, but the grammar doesn't.

## Table of Contents

- [Episodes](#episodes)
- [Getting Started](#getting-started)
  - [Layout](#layout)
  - [Setup](#setup)
  - [Run the Numbers](#run-the-numbers)
  - [Run the Tests](#run-the-tests)
- [Glossary](#glossary)
- [Roadmap](#roadmap)
- [How This Was Made](#how-this-was-made)

## Episodes

The series is in progress, and we'll update the repo as we publish.

| Part | Episode | Tutorial | Video |
|---|---|---|---|
| 1 | 88% Accuracy From a Model That Always Says No | [Where We Start](imbalanced-metrics/README.md#where-we-start-88-percent-for-knowing-nothing) | [Watch](https://www.youtube.com/watch?v=GFzDvCZvspY) |
| 2 | Choosing a Metric for Imbalanced Classification | [`imbalanced-metrics/README.md`](imbalanced-metrics/README.md) | [Watch](https://www.youtube.com/watch?v=eY2Zn6ejakI) |

Both parts use the same data: 45,211 customers a Portuguese bank phoned about a term deposit, about 12% of whom said yes.

## Getting Started

Following along is the best way to lock in. Every number in the tutorial is printed by a script you can run, so you don't have to take our word for any of it.

### Layout

```text
imbalanced-metrics/     Parts 1 and 2: the tutorial, the script and the tests
  metrics.py            computes every number in the tutorial
  data/                 one model's saved test-set scores, and the expected values
  figures/              stills from the video

glossary/               metric definitions and formulas, shared across episodes

u31-… to u35-…          stubs for the LLM evals episodes (see Roadmap)
results/                stub for the results of the final eval
```

### Setup

You need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/). uv takes care of Python (3.11 or later) and the packages the first time you run something.

```sh
git clone https://github.com/Peleke/mirrors.git
cd mirrors/imbalanced-metrics
```

### Run the Numbers

```sh
uv run metrics.py
```

There's no training run to sit through: the script starts from saved scores. The [tutorial](imbalanced-metrics/README.md) explains what it prints.

### Run the Tests

```sh
uv run pytest
```

You should see `50 passed`. The tests check the printed values against the ones the video's figures were built from.

## Glossary

Forgot which one recall is? Everybody does. Definitions, formulas and when to use each metric are in the [classification metrics glossary](glossary/classification-metrics.md).

## Roadmap

We're building as we go. This is the captain's log.

> **12/20/2026**. Parts 1 and 2 are in the can. Next: the yardstick every model has to beat, a baseline that knows nothing.

After that come the LLM evals, worked on an agent that answers questions from a database. The agent isn't public yet, and the folders below are stubs: they print their section headings, and that's it.

| Folder | What it will cover |
|---|---|
| `u31-threat-models/` | Threat models, specs, and whether a model *can* do something or *will* |
| `u32-datasets-baselines/` | Gold sets and the do-nothing baseline |
| `u33-running-evals/` | Running an eval, and reading the transcript before the score |
| `u34-agent-evals/` | Agent evals, and why a failed run isn't proof it can't |
| `u35-control/` | Putting the eval in the merge path |
| `results/` | The full eval, with the plan written down before the run |

These follow the sections of [ARENA's LLM evals chapter](https://learn.arena.education/chapter3_llm_evals/), which is excellent, and which you should do. We don't copy its exercises; we apply its ideas to a different problem.

## How This Was Made

Scaffolding, plumbing and first drafts of the READMEs were generated with AI assistance. Design decisions and notebook content are the author's.
