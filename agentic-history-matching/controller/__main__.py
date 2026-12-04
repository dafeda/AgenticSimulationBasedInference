"""Run preparation, live LLM search, and protected evaluation from one YAML config."""

import argparse
from pathlib import Path
from time import perf_counter

from controller.artifacts import export_run
from controller.config import RunConfig, load_config
from controller.experiment import Evidence, acquire_monitor, evaluate_selection, prepare_case
from controller.progress import ProgressSection, logger, terminal_progress
from controller.proposer import run_agent_search
from controller.search import SearchController
from controller.well_design import choose_monitor
from pressure_case import PressureCase


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Locate faults from synthetic pressure observations "
            "with a live LLM through a Pydantic AI model provider"
        ),
        epilog=(
            "The LLM proposes fault placements; ES-MDA fits their contrasts. "
            "Adaptive mode chooses one passive observation well by expected information gain. "
            "Truth and final observations are withheld during search. "
            "Live requests may incur provider charges. "
            "Progress and a short final summary are written to stderr. "
            "Set output in the YAML to export artifacts to a new directory."
        ),
    )
    parser.add_argument(
        "config",
        type=Path,
        help="YAML config",
    )
    args = parser.parse_args()

    with terminal_progress():
        started = perf_counter()
        logger.info("Loading config: %s", args.config)
        config = load_config(args.config)
        output = config.output
        if output is not None and output.exists():
            raise FileExistsError(
                f"output already exists: {output}; choose a different output path "
                "or delete it manually before running"
            )
        logger.info(
            "Run started: model=%s; realizations=%d; inference seed=%d; output=%s",
            config.model,
            config.realizations,
            config.seed,
            output if output is not None else "disabled",
        )
        logger.info("Preparing synthetic observations; truth and final readings stay protected")
        case = PressureCase()
        if config.adaptive_well:
            # The first search ends before the production pulse and any monitor measurements.
            decision_time = case.conditioning_end_s
            case = PressureCase(validation_end_s=decision_time, final_end_s=decision_time)
        evidence, protected = prepare_case(case)
        logger.info("Search started: evaluate the no-fault baseline, then request fault placements")
        selection, transcript = run_agent_search(_search(case, evidence, config), config.model)
        initial_selection = None
        initial_transcript = ""
        well_design = None
        if config.adaptive_well:
            initial_selection, initial_transcript = selection, transcript
            initial_id = selection.summary["selected_candidate_id"]
            initial_hypothesis = selection.candidates[initial_id].hypothesis

            design = choose_monitor(
                case, evidence.host_permeability_m2, evidence.conditioning_pa, config.seed
            )
            well_design = design.summary
            best = well_design["site_ranking"][0]
            x, y = best["site_m"]
            logger.info(
                "Passive monitor committed at (%.1f, %.1f) m: %.2f expected additional bits",
                x,
                y,
                best["additional_information_bits"],
            )
            first_readings = evidence.conditioning_pa.size
            case, evidence, protected = acquire_monitor(case, evidence, protected, design.site)
            acquired = evidence.conditioning_pa[first_readings:].reshape(-1, len(case.gauge_ids))
            probabilities = design.acquired_probabilities(case, acquired)
            well_design["layout_probabilities_after_acquisition"] = probabilities
            logger.info("Starting fault search with the new monitor observations")
            selection, transcript = run_agent_search(
                _search(case, evidence, config),
                config.model,
                follow_up={
                    "previous_selected_hypothesis": initial_hypothesis.specification(case),
                    "previous_evaluations": [
                        {
                            "hypothesis": fit.hypothesis.specification(case),
                            "conditioning_rmse_pa": fit.summary["conditioning_rmse_final_pa"],
                        }
                        for fit in initial_selection.candidates.values()
                    ],
                    "selected_site_m": best["site_m"],
                    "additional_information_bits": best["additional_information_bits"],
                    "suggested_layouts": [item["hypothesis"] for item in probabilities[:5]],
                },
            )

        report, images = evaluate_selection(evidence, protected, selection, case)
        if initial_selection is not None:
            report["adaptive_well"] = {
                "well_count": len(case.gauge_ids),
                "selected_site_m": well_design["selected_site_m"],
                "additional_information_bits": best["additional_information_bits"],
                "west_only": {
                    "selected_hypothesis": initial_hypothesis.specification(case),
                    "structural_truth_recovered": initial_hypothesis == protected.hypothesis,
                    "fault_placement_recovery": {
                        fault.orientation: fault in initial_hypothesis.faults
                        for fault in protected.hypothesis.faults
                    },
                    "model_calls": initial_selection.summary["model_calls"],
                    "simulator_calls": initial_selection.summary["simulator_calls"],
                },
                "design_simulator_calls": well_design["simulator_calls"],
            }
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
                initial_selection=initial_selection,
                initial_transcript=initial_transcript,
                well_design=well_design,
            )
        _log_summary(report, perf_counter() - started, exports)


def _search(case: PressureCase, evidence: Evidence, config: RunConfig) -> SearchController:
    return SearchController(
        evidence.conditioning_pa,
        evidence.validation_pa,
        case=case,
        host_permeability_m2=evidence.host_permeability_m2,
        realizations=config.realizations,
        seed=config.seed,
        max_evaluations=config.max_evaluations,
        max_model_calls=config.max_model_calls,
    )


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
    if hypothesis["kind"] == "fault":
        structure += f", center {hypothesis['center_fraction']:.1%}"
    elif hypothesis["kind"] == "fault_pair":
        structure += (
            f", x-center {hypothesis['vertical_center_fraction']:.1%}"
            f", y-center {hypothesis['horizontal_center_fraction']:.1%}"
        )
    scores = selected["final"]
    placements = report["fault_placement_recovery"]
    adaptive = report.get("adaptive_well")
    resources = (
        f"Resources: {report['model_calls']} LLM requests; "
        f"{report['simulator_calls']} search simulator calls"
    )
    adaptive_details = ()
    if adaptive is not None:
        west = adaptive["west_only"]
        x, y = adaptive["selected_site_m"]
        recovered = sum(west["fault_placement_recovery"].values())
        adaptive_details = (
            f"Passive well: ({x:g}, {y:g}) m; "
            f"{adaptive['additional_information_bits']:.2f} expected additional bits",
            f"Fault placements recovered with west well only: {recovered}/{len(placements)}",
        )
        resources = (
            f"Resources: {west['model_calls'] + report['model_calls']} LLM requests; "
            f"{west['simulator_calls'] + report['simulator_calls']} search + "
            f"{adaptive['design_simulator_calls']} design simulator calls"
        )
    logger.info(
        ProgressSection(
            "EXPERIMENT COMPLETE",
            (
                f"Search outcome: {str(report['search_outcome']).capitalize()} "
                "(conditioning/validation checks)",
                f"Selected structure: {structure}",
                *adaptive_details,
                f"Fault placements recovered: {sum(placements.values())}/{len(placements)}",
                f"Protected final pressure RMSE: {scores['rmse_pa']:,.0f} Pa",
                f"Protected final 90% interval coverage: {scores['coverage_90']:.1%} "
                "of observations",
                resources,
                f"Run complete in {elapsed_seconds:.2f}s",
                *(f"Saved: {path}" for path in exports),
            ),
        )
    )


if __name__ == "__main__":
    main()
