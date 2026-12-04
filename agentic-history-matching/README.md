# Agentic history matching

Two experiments use a language model to propose geological structures and ES-MDA to fit their permeability parameters against synthetic pressure measurements. Each experiment freezes its selection before scoring it against protected final observations.

| Experiment | Script | Default output |
| --- | --- | --- |
| [Fixed wells](fixed-wells.md): find a single low-permeability band using four prescribed wells | [`run_fixed_wells.py`](run_fixed_wells.py) | `runs/experiment-01/` |
| [Adaptive well](adaptive-well.md): locate faults by choosing where to place a second pressure gauge | [`run_adaptive_well.py`](run_adaptive_well.py) | `runs/adaptive-well-01/` |

## Quick start

Requires `uv` and Python 3.13. Both experiments default to `github-copilot:claude-sonnet-5.5`. Copy [`.env.example`](.env.example) to `.env` in this directory and set `GITHUB_COPILOT_API_KEY`.

Either experiment can also use an OpenAI or OpenAI-compatible model. Set `MODEL` in the script to an `openai-responses:` or `openai-chat:` model ID, set `OPENAI_API_KEY`, and set `OPENAI_BASE_URL` if using a custom endpoint.

From the repository root:

```bash
uv sync --project agentic-history-matching --locked
uv --directory agentic-history-matching run --locked --env-file .env python run_fixed_wells.py
uv --directory agentic-history-matching run --locked --env-file .env python run_adaptive_well.py
```

Edit `MODEL`, `REALIZATIONS`, `SEED`, `MAX_EVALUATIONS`, `MAX_MODEL_CALLS`, or `OUTPUT` at the top of the script to change its run settings. `SEED` controls the numerical inference, not the model's replies. For another export, choose a new `OUTPUT` directory; relative paths are resolved from the script's directory. Set `OUTPUT = None` to run in memory. Both scripts print progress and a final summary to stderr.

The experiment descriptions include the hidden truth and are intended for operators.
