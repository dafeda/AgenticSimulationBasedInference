# Agentic history matching: locating faults

This experiment adapts ideas from [Murphy's (2026) Model Discovery Agent (MDA)](#relationship-to-murphy-2026) to a history-matching problem: locating faults in a heterogeneous reservoir. Different fault layouts can match the pressure at the initial well. The adaptive experiment chooses a second well where the remaining layouts predict different responses.

The LLM proposes **fault placements**, while **ES-MDA** fits the permeability contrast inside each proposed fault zone. Residuals guide revisions, validation scores rank models, and protected final observations test the frozen model's pressure forecasts under predefined changes in injection and production rates.

The experiment:

1. Draws the shared host permeability map, places the hidden faults, and generates noisy pressure observations.
2. Evaluates the unfaulted map as the no-fault baseline.
3. Lets the agent propose one fault or a pair, then uses ES-MDA to fit the contrast of each proposed fault to the conditioning observations.
4. In adaptive mode, chooses and measures at one passive well, then lets the agent revise its fault proposals.
5. Locks in the selected model and ensemble before grading against protected observations and fault locations.

**Operator-only:** this README describes the hidden truth. Do not give it to the hypothesis-proposing agent, called the *proposer* in the code.

## Quick start

Requires `uv`, Python 3.13, and credentials for an OpenAI or OpenAI-compatible endpoint.

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in this directory's `.env` (see [`.env.example`](.env.example)).

Only OpenAI provider dependencies are installed by default. To use Anthropic or Google, add the corresponding extra to `pydantic-ai-slim` in `pyproject.toml`, regenerate `uv.lock` with `uv lock --project agentic-history-matching` from the repository root, and configure the provider's model and credentials.

From the repository root:

```bash
uv sync --project agentic-history-matching --locked
uv --directory agentic-history-matching run --locked --env-file .env python -m controller configs/adaptive.yaml
```

The adaptive run exports to `runs/adaptive-well-01/`. For the original single-well comparison, run:

```bash
uv --directory agentic-history-matching run --locked --env-file .env python -m controller configs/run.yaml
```

The single-well configuration exports to `runs/one-well-01/`. Both configurations print progress and a final summary to stderr. Set `output` to a new directory for another run or comment it out for an in-memory run. Relative paths are resolved from the YAML file's directory.

## Adaptive well placement

The first LLM search sees only the **32 hourly readings from the west well**. At hour 32, the controller scores 16 predeclared sites for a passive pressure gauge. The west well follows the same rate schedule in both configurations; adding a passive well changes where pressure is measured, with zero injection or production at the new site.

The design objective is the extra information about the discrete fault layout \(G\) in a monitor's eight hourly readings \(Y_s\), given the first-round data \(D\) and the eight west-well readings \(Y_w\) that would be collected anyway:

\[
I(G;Y_s\mid D,Y_w)=I(G;Y_w,Y_s\mid D)-I(G;Y_w\mid D).
\]

The controller considers every layout allowed by the hypothesis grammar, including layouts the LLM has not proposed. The prior assigns equal mass to zero, one, and two faults, and equal mass within each count. A Laplace approximation integrates over each layout's fault contrasts using the same contrast prior as ES-MDA. The controller keeps layouts covering at least 99.99% of the approximate probability, linearizes the pressure forecasts about the fitted contrasts, and estimates mutual information by Monte Carlo. Validation CRPS remains a forecast score.

After committing to the highest-scoring site, the controller acquires pressures at the two wells from hours **33–40**. It updates the approximate layout ranking and gives the LLM the new readings and a shortlist. The second LLM search evaluates its own proposals using ES-MDA. Hours **41–48** supply validation scores; hours **49–64** stay protected until the final selection is frozen. There are no monitor readings before installation. Each round has its own hypothesis and LLM request budget.

`search/well_design.json` records the site ranking in bits and layout probabilities before and after acquisition. `search/west_only/` records the first search. The protected report compares exact fault recovery before and after acquiring the monitor, separately from pressure forecast scores. One adaptive run tests whether two wells suffice for this synthetic case.

## Shared host rock and hidden faults

![Schematic of the 100 m × 100 m reservoir, showing a vertical fault zone spanning x = 60–70 m, a horizontal fault zone spanning y = 50–60 m, and one well with a colocated pressure gauge in the southwest compartment.](assets/reservoir.svg)

The circle marks the well; the diamond at its center marks the pressure gauge. The gauge measures idealized reservoir pressure.

- **Host rock:** Draw a unit-variance Gaussian field $Z$ on the 20 × 20 grid from a Matérn 3/2 covariance with a 20 m length scale (seed 11). The permeability is $100\,\mathrm{mD}\,\exp(0.35 Z)$. The draw is independent of the faults and pressure observations. The same fixed map is used for truth generation and every candidate.
- **Vertical fault:** A 10 m wide zone centered at x = 65 m and spanning the full y-direction. Its permeability is 5% of the local host permeability. “Vertical” refers to the 2D map, not depth.
- **Horizontal fault:** A 10 m wide zone centered at y = 55 m and spanning the full x-direction. Its permeability is 10% of the local host permeability. At the intersection the lower multiplier applies, so the four crossing cells use 5% of the local host permeability.

**Well:** The west well injects, produces, or is shut in according to the [control schedule](#well-and-controls).

## Which measurements can the agent see?

The agent can see the well location, injection/production schedule, and shared host-field recipe, but cannot change them. The actual number and placement of faults, their contrasts, the faulted permeability map, and final observations are held for the final grader. An exported run saves these data under `protected/` and the unfaulted map in `evidence/host_permeability.npz`.

In the single-well run, the west gauge is observed at the end of every one-hour simulation step: 64 observations in total. The adaptive schedule above changes how the measurements are split between rounds.

| Measurements | Purpose | What the agent receives |
| --- | --- | --- |
| **Conditioning**, 0–32 hours | Fit each proposed fault's contrast to these 32 observations. | Raw observations, times/locations, predictions, and residuals. |
| **Validation**, 32–48 hours | Rank hypotheses using 16 observations excluded from parameter fitting. | Validation scores, not raw observations. These scores guide search. |
| **Protected final**, 48–64 hours | Grade the frozen selection using 16 further observations. | Nothing during search. |

## How the experiment works

The experiment separates **model-structure search** from **parameter fitting** through two loops:

- **Outer loop:** The LLM proposes fault orientations and centers using observations and numerical feedback.
- **Inner loop:** The controller holds each proposed layout fixed, fits one contrast per fault with ES-MDA, and scores its forecasts.

A **hypothesis** is a proposed model structure. Each **candidate** pairs one structure with a parameter ensemble for numerical evaluation.

| Term | Meaning here |
| --- | --- |
| **Model structure**, `m` | The shared host map with no fault, one fault, or a vertical–horizontal pair at specified centers. All faults are two cells (10 m) wide. |
| **Model parameters**, `θ` | One **contrast** per fault: the ratio of faulted to unfaulted permeability along that fault. The no-fault baseline has no fitted parameter. |

The code calls the layout types **families**: `no_fault`, `vertical_fault`, `horizontal_fault`, and `fault_pair`.

For example, a contrast of **0.02** reduces a faulted cell from **100 mD** to **2 mD**. A neighboring faulted cell with a different host value has a different permeability.

### A complete agent run

```text
Setup:
  Draw the shared host map and generate noisy observations from the hidden faults
  Keep truth and protected-final observations unavailable to the proposer
  Construct SearchController

Outer loop — run_agent_search(search, model):
  Evaluate the predeclared no-fault baseline using SearchController.evaluate(...)
  Give the proposer public evidence and the completed baseline result

  While search is open and model requests remain:
    Supply current status/budgets; retain earlier evidence/results in history
    LLM chooses one action with a rationale:
      evaluate_hypothesis(structure):
        SearchController.evaluate(structure) → completed feedback → next turn
      finish_search(adequate | inadequate | uncertain):
        Rank completed candidates by validation CRPS (lower is better)
        Reject an adequate claim unless the top-ranked candidate has
          conditioning and validation RMSE <= 2 × measurement-noise std
        If rejected, allow correction; otherwise freeze the outcome
          and selected structure/fitted ensemble

  If the model-request limit is reached before an accepted finish:
    Freeze as uncertain using the same validation-ranking rule

Candidate evaluation — SearchController.evaluate(structure), called above:
  Validate proposal; return existing result for an equivalent structure
  Otherwise check the remaining budget
  For a candidate with faults, sample a contrast ensemble per fault from a fixed prior
  Inner loop for candidates with faults — repeat 4 times, keeping placements fixed:
    Apply the contrasts to the shared host map and simulate conditioning history
    Update the contrasts with ES-MDA using conditioning observations only
  Forecast full history with the fitted ensemble
  For the no-fault baseline, simulate the unfaulted map once for a noise-added forecast ensemble
  Keep fitted parameters, simulated responses, and noise-added predictions in memory
  Return conditioning RMSE/residuals, validation scores,
         parameter summaries, and the adequacy-check result

Protected assessment — after selection is frozen:
  Grade the frozen selection's final-period forecasts and truth recovery,
  without refitting or reselection
```

An exported run includes the observations and fitted ensembles, `search/selection.json` with the validation ranking and selected candidate, `search/run.json` with the inference settings and budgets, and `search/proposer/messages.jsonl` with the proposer transcript. The final JSON report and diagnostic plots are saved under `protected/evaluation/`.

Only completed candidate evaluations are recorded. Numerical failures abort the experiment rather than leaving failed candidates in the ranking.

### What instructs the agent?

The LLM's instructions are `SYSTEM_PROMPT` in [`controller/proposer.py`](controller/proposer.py). Tool returns add completed evaluations, and each turn receives a compact current-status and budget update.

The agent uses **pressure mismatches**—differences between ensemble-mean simulated pressure and measured pressure, divided by the measurement-noise standard deviation—to propose a different permeability layout. The prompt asks it to explain these mismatches using the conditioning observations and known well controls. Validation scores also guide its proposals.

The agent has two tools:

- `evaluate_hypothesis`: validate, fit, and score one candidate before returning completed results.
- `finish_search`: freeze an `adequate`, `inadequate`, or `uncertain` outcome. An `adequate` claim must pass the numerical error check below; `uncertain` allows insufficient evidence or budget.

The controller evaluates the no-fault baseline before the LLM runs. The **hypothesis grammar** for `evaluate_hypothesis` permits a single `fault` with `orientation` and `center_fraction`, or a `fault_pair` with one center per orientation. For example:

```json
{
  "hypothesis": {
    "kind": "fault_pair",
    "vertical_center_fraction": 0.60,
    "horizontal_center_fraction": 0.50
  },
  "reason": "Test whether two faults explain the pressure buildup and shut-in mismatches."
}
```

Centers are fractions of the domain along x for a vertical fault or y for a horizontal fault. On this grid each center must lie between 0.10 and 0.90. The controller snaps each to the nearest 5 m grid line; equivalent proposals reuse the same result. The default budget allows three proposals after the baseline. The protected grader checks exact recovery separately for each fault.

Priors, likelihood, observation error, solver, cutoffs, and scoring remain controller-owned and fixed. Diagonal faults and multiple faults of the same orientation are unsupported.

## What the simulator calculates

The simulator uses [FiPy](https://www.ctcms.nist.gov/fipy/) to solve pressure diffusion:

$$
S\frac{\partial p}{\partial t}
=\nabla\cdot\left(\frac{k(x;m,\theta)}{\mu}\nabla p\right)+q(x,t)
$$

| Term | Meaning |
| --- | --- |
| $p(x,t)$ | Fluid pressure (Pa) at spatial position $x$ (2D, in m) and time $t$ (s). |
| $k(x;m,\theta)$ | Permeability field (m²), determined by layout $m$ and parameters $\theta$. |
| $m$ | Layout: no fault, one fault, or a perpendicular pair with specified centers. |
| $\theta$ | One contrast per fault in the layout. |
| $S$ | Storage coefficient: fluid volume stored per bulk volume per unit pressure increase; fixed at `1e-9` Pa⁻¹. |
| $\mu$ | Fluid dynamic viscosity; fixed at `1e-3` Pa·s. |
| $q(x,t)$ | Injection/production rate per bulk volume (s⁻¹); positive injects, negative produces. |
| $\partial p/\partial t$ | Pressure-change rate (Pa/s). |
| $\nabla p$ | Spatial pressure gradient (Pa/m). |
| $\nabla\cdot$ | Divergence, measuring a vector field's net outward flux per unit volume. |

The equation predicts pressure changes caused by flow, injection, and production. It combines fluid conservation with **Darcy's law**, $\mathbf{u}=-(k/\mu)\nabla p$, where $\mathbf{u}$ is volumetric flow per bulk cross-sectional area (m/s), directed from high to low pressure.

Storage, viscosity, and initial pressure are fixed; exterior boundaries are no-flow. Gravity and multiphase flow are excluded; this is a simplified pressure-inference example, not a realistic reservoir model.

### Well and controls

The west well and its pressure gauge are at `(x, y) = (0.20, 0.25)` in fractions of the domain length.

Rates below are multipliers of **`Q = 1e-4` m³/s**. Positive rates inject; negative rates produce. During shut-in the rate is zero. In the closed reservoir, net injection or production changes the stored fluid volume and average pressure.

The table below shows the well schedule for the 64-hour experiment, split into conditioning, validation, and protected final periods.

| Time (hours) | Steps | West rate / Q | Use |
| --- | --- | --- | --- |
| 0–8 | 1–8 | +1.0 | Conditioning |
| 8–32 | 9–32 | 0 | Conditioning |
| 32–40 | 33–40 | -0.6 | Validation |
| 40–48 | 41–48 | 0 | Validation |
| 48–56 | 49–56 | +0.4 | Protected final |
| 56–64 | 57–64 | 0 | Protected final |

## How parameter fitting works

For each proposed fault, ES-MDA keeps the geometry and host map fixed and updates one parameter:

| Parameter | Prior | Interpretation |
| --- | --- | --- |
| Fault contrast, `r` | `logit(r) ~ Normal(logit(0.02), 1.3)` | Faulted-to-unfaulted permeability ratio between zero and one, with prior median **0.02**. |

The prior is independent across faults. Each faulted cell uses its local host permeability multiplied by `r`. At the intersection of two faults, the smaller `r` applies. The controller updates the logit-transformed contrasts and converts them back to keep the permeability reductions bounded.

## Relationship to Murphy (2026)

Murphy's MDA learns **mechanistic world models**: scientifically meaningful models that explain observations and predict responses to interventions. This experiment keeps the pressure-diffusion equation fixed and searches only the permeability representation. It adapts MDA's separation between LLM structure proposals and numerical parameter fitting, not the full algorithm (Section 3; Appendix A.3 and A.8). MDA names Murphy's discovery agent, not the ES-MDA inference algorithm.

- **Bounded hypothesis-space expansion:** in Murphy's **M-open** setting, the current hypothesis class can be insufficient and is expanded through new proposals. Here the evaluated candidate pool grows from the no-fault baseline to proposed fault placements, but the reviewed grammar never changes; the fixed truth lies within that grammar. This is a bounded analogue of M-open expansion, not open-ended mechanism discovery.
- **Parameter fitting and ranking models by validation scores:** ES-MDA fits fault contrasts within each proposed layout. The finalized search ranks the evaluated candidates by validation **CRPS** (continuous ranked probability score). The adaptive design uses separate approximate Bayesian layout weights.
- **Adaptive experiment design:** the optional second well uses Murphy's model-discrimination objective ([Appendix A.9](https://arxiv.org/html/2608.09696v5#A1.SS9)), with mutual information estimated from approximate predictive distributions. Injection and production controls are prescribed.
- **Independent final assessment:** validation scores guide proposals and therefore participate in search. Only protected final observations remain independent of search and assess the frozen selection without refitting.

The adaptive experiment tests one new location. Sequential drilling beyond two wells and proposals outside the grammar are outside this example.

## References

- Murphy, Kevin (2026). *Model Discovery Agent: LLM-Assisted Bayesian Experiment Design for Data-Efficient Discovery of Mechanistic World Models*. Section 3 and Appendix A.3/A.8. Reference key: `murphy2026`; source document: `murphy2026_model_discovery_agent.pdf`.
