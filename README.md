# mirrors

Companion code for a series on LLM evals, worked on a real database agent. Each folder pairs with one Substack issue
and one YouTube episode, and covers one section of ARENA chapter 3 (LLM Evaluations): threat models and specs,
datasets and baselines, running evals, agent evals, and control.

| folder | section | episode | issue |
|---|---|---|---|
| `u31-threat-models/` | [3.1] threat models, specification, capability vs propensity | pending | pending |
| `u32-datasets-baselines/` | [3.2] gold sets and the do-nothing baseline | pending | pending |
| `u33-running-evals/` | [3.3] running an eval and reading what it did | pending | pending |
| `u34-agent-evals/` | [3.4] agent evals and elicitation | pending | pending |
| `u35-control/` | [3.5] control: the eval in the merge path | pending | pending |
| `results/` | the demo's pre-registered results | pending | pending |
| `imbalanced-metrics/` | reading a classifier under class imbalance: thresholds, prevalence, AUROC vs average precision | [Part 1](https://www.youtube.com/watch?v=GFzDvCZvspY) · [Part 2](https://www.youtube.com/watch?v=eY2Zn6ejakI) | <!-- ASSET id=c2-issue kind=link source=substack --> added at publish |

The worked example (a database agent scored on fixtures with known answers) lives in its own repo, `db-agent-evals`.

ARENA chapter 3: https://learn.arena.education/chapter3_llm_evals/ . This repo doesn't copy ARENA's exercises; it
applies the ideas to a different problem.

## Run a folder

```sh
git clone https://github.com/Peleke/mirrors.git
cd mirrors/u31-threat-models
uv run notebook.py
```

## How this was made

Scaffolding and plumbing (pyproject files, notebook stubs, this README's structure) were generated with AI
assistance. Design decisions and notebook content are the author's.
