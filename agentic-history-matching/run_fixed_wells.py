"""Infer a hidden permeability band from four fixed wells."""

import argparse
from pathlib import Path
from time import perf_counter

from pydantic_ai.models import Model

from controller.progress import ProgressSection, logger, terminal_progress
from fixed_wells.artifacts import export_run
from fixed_wells.experiment import evaluate_selection, prepare_case
from fixed_wells.pressure_case import PressureCase
from fixed_wells.proposer import run_agent_search
from fixed_wells.search import SearchController

MODEL = "github-copilot:claude-sonnet-5.5"
REALIZATIONS = 50
SEED = 7
MAX_EVALUATIONS = 3  # Includes the homogeneous baseline.
MAX_MODEL_CALLS = 6
OUTPUT: Path | None = Path("runs/experiment-01")  # Relative to this file; None runs in memory.


def main(*, model: str | Model = MODEL, output: Path | None = OUTPUT) -> None:
    with terminal_progress():
        started = perf_counter()
        if output is not None:
            output = (Path(__file__).resolve().parent / output).resolve()
            if output.exists():
                raise FileExistsError(f"output already exists: {output}; choose a new OUTPUT path")
        logger.info(
            "Run started: model=%s; realizations=%d; inference seed=%d; output=%s",
            model,
            REALIZATIONS,
            SEED,
            output if output is not None else "disabled",
        )
        logger.info("Preparing synthetic observations; truth and final readings stay protected")
        case = PressureCase()
        evidence, protected = prepare_case(case)
        logger.info("Search started: fit the homogeneous baseline, then request LLM proposals")
        search_controller = SearchController(
            evidence.conditioning_pa,
            evidence.validation_pa,
            case=case,
            realizations=REALIZATIONS,
            seed=SEED,
            max_evaluations=MAX_EVALUATIONS,
            max_model_calls=MAX_MODEL_CALLS,
        )
        logger.info("Starting agent-guided history-matching search")
        selection, transcript = run_agent_search(search_controller, model)
        report, images = evaluate_selection(evidence, protected, selection, case)
        exports = ()
        if output is not None:
            logger.info("Exporting run artifacts: %s", output)
            exports = export_run(
                output,
                case=case,
                evidence=evidence,
                protected=protected,
                selection=selection,
                transcript=transcript,
                report=report,
                images=images,
            )
        _log_summary(report, perf_counter() - started, exports)


def _log_summary(
    report: dict[str, object], elapsed_seconds: float, exports: tuple[Path, ...]
) -> None:
    """Summarize the frozen selection and list any exported report files."""
    selected = next(
        candidate
        for candidate in report["candidates"]
        if candidate["candidate_id"] == report["selected_candidate_id"]
    )
    hypothesis = selected["hypothesis"]
    structure = str(report["selected_family"]).replace("_", " ").capitalize()
    if hypothesis["kind"] == "band":
        structure += (
            f", center {hypothesis['center_fraction']:.1%}"
            f", width {hypothesis['width_fraction']:.1%}"
        )
    scores = selected["final"]
    logger.info(
        ProgressSection(
            "EXPERIMENT COMPLETE",
            (
                f"Search outcome: {str(report['search_outcome']).capitalize()} "
                "(conditioning/validation checks)",
                f"Selected structure: {structure}",
                "Structural truth recovered: "
                f"{'Yes' if report['structural_truth_recovered'] else 'No'}",
                f"Protected final pressure RMSE: {scores['rmse_pa']:,.0f} Pa",
                f"Protected final 90% interval coverage: {scores['coverage_90']:.1%} "
                "of observations",
                f"Resources: {report['model_calls']} LLM requests; "
                f"{report['simulator_calls']} simulator calls",
                f"Run complete in {elapsed_seconds:.2f}s",
                *(f"Saved: {path}" for path in exports),
            ),
        )
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
