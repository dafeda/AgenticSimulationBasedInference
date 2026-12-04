"""Export a completed experiment for later inspection."""

import json
from collections.abc import Iterator, Mapping
from errno import EEXIST, ENOTEMPTY
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from controller.experiment import Evidence, ProtectedData
from controller.local import realization_ids
from controller.search import FrozenSelection
from pressure_case import Phase, PressureCase


def export_run(
    output: Path,
    *,
    case: PressureCase,
    evidence: Evidence,
    protected: ProtectedData,
    selection: FrozenSelection,
    transcript: str,
    report: dict[str, object],
    images: Iterator[bytes],
    initial_selection: FrozenSelection | None = None,
    initial_transcript: str = "",
    well_design: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    """Publish the run once all artifacts have been written successfully."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".history-matching-") as temporary:
        staging = Path(temporary) / "run"
        evidence_dir = staging / "evidence"
        protected_dir = staging / "protected"
        _write_arrays(
            evidence_dir / "host_permeability.npz",
            permeability_m2=evidence.host_permeability_m2,
        )
        observation_ids = case.observation_ids
        observed = case.observation_mask.ravel()
        for phase, directory, values in (
            (Phase.CONDITIONING, evidence_dir, evidence.conditioning_pa),
            (Phase.VALIDATION, evidence_dir, evidence.validation_pa),
            (Phase.FINAL, protected_dir, protected.final_pa),
        ):
            _write_arrays(
                directory / f"{phase.value}.npz",
                values_pa=values,
                observation_ids=observation_ids[case.phase_mask(phase)],
            )
        _write_arrays(
            protected_dir / "truth.npz",
            permeability_m2=protected.permeability_m2,
            clean_responses_pa=protected.simulation.responses_pa[observed],
            observation_ids=observation_ids[observed],
        )
        _write_json(
            protected_dir / "truth.json",
            {
                "schema_version": 7,
                "family": protected.hypothesis.family,
                "hypothesis": protected.hypothesis.specification(case),
                "fault_contrasts": dict(
                    zip(protected.hypothesis.contrast_names, protected.fault_contrasts, strict=True)
                ),
                "noise_seed": protected.noise_seed,
                "noise_rng_state_after": protected.noise_rng_state_after,
                "monitor_noise_seed": protected.monitor_noise_seed,
                "truth_simulator_calls": report["truth_simulator_calls"],
                "max_balance_error_m3": protected.simulation.max_balance_error_m3,
            },
        )
        search = staging / "search"
        _write_json(search / "selection.json", selection.summary)
        _write_json(search / "run.json", selection.settings)
        if well_design is not None:
            _write_json(search / "well_design.json", well_design)
        if initial_selection is not None:
            _write_json(search / "west_only" / "run.json", initial_selection.settings)
            _write_json(search / "west_only" / "selection.json", initial_selection.summary)
            initial_log = search / "west_only" / "messages.jsonl"
            initial_log.write_text(initial_transcript, encoding="utf-8")
        for candidate_id, fit in selection.candidates.items():
            directory = search / candidate_id
            _write_json(directory / "candidate.json", fit.settings)
            _write_json(directory / "result.json", fit.summary)
            _write_arrays(
                directory / "posterior.npz",
                parameters=fit.parameters,
                responses_pa=fit.responses_pa[observed],
                predictions_pa=fit.predictions_pa[observed],
                realization_ids=realization_ids(fit.parameters.shape[1]),
                parameter_names=np.array(fit.settings["parameter_names"], dtype=np.str_),
                observation_ids=observation_ids[observed],
            )
        transcript_path = search / "proposer" / "messages.jsonl"
        transcript_path.parent.mkdir()
        transcript_path.write_text(transcript, encoding="utf-8")

        evaluation = protected_dir / "evaluation"
        evaluation.mkdir()
        diagnostic_files = []
        for page, image in enumerate(images, start=1):
            filename = "diagnostics.png" if page == 1 else f"diagnostics_{page:02d}.png"
            (evaluation / filename).write_bytes(image)
            diagnostic_files.append(filename)
        _write_json(evaluation / "report.json", {**report, "diagnostic_files": diagnostic_files})

        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        try:
            staging.rename(output)
        except OSError as error:
            if error.errno in (EEXIST, ENOTEMPTY):
                raise FileExistsError(f"output already exists: {output}") from error
            raise
    destination = output / evaluation.relative_to(staging)
    return tuple(destination / name for name in ("report.json", *diagnostic_files))


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_arrays(path: Path, **arrays: NDArray[np.generic]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, allow_pickle=False, **arrays)
