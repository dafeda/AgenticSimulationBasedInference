"""Regression checks for the adaptive observation and model-request boundaries."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from scipy.special import expit

from controller import __main__ as cli
from controller.config import RunConfig
from controller.experiment import acquire_monitor, prepare_case
from controller.proposer import run_agent_search
from controller.well_design import _pressure_and_jacobian, choose_monitor
from numerical.geology import permeability_field
from numerical.pressure import PressureModel
from pressure_case import Phase, PressureCase


class AdaptiveWellTest(unittest.TestCase):
    def test_pressure_derivatives_match_the_solver(self) -> None:
        case = PressureCase(monitor_sites=((0.125, 0.625),))
        evidence, protected = prepare_case(case)
        model = PressureModel(case)
        host = evidence.host_permeability_m2
        hypothesis = protected.hypothesis
        logits = np.array([-3.0, -2.2])
        pressure, jacobian = _pressure_and_jacobian(model, host, hypothesis, logits, 40)

        def simulate(parameters):
            field = permeability_field(host, hypothesis.faults, expit(parameters))
            return model.simulate(field, 40).responses_pa

        np.testing.assert_array_equal(pressure, simulate(logits))
        delta = 1e-4
        for i, direction in enumerate(delta * np.eye(2)):
            expected = (simulate(logits + direction) - simulate(logits - direction)) / (2 * delta)
            np.testing.assert_allclose(jacobian[:, i], expected, rtol=1e-6, atol=0.006)

    def test_design_then_acquisition_then_second_search(self) -> None:
        cutoff = PressureCase().conditioning_end_s
        west_case = PressureCase(validation_end_s=cutoff, final_end_s=cutoff)
        west, hidden = prepare_case(west_case)
        stages = []

        def design_from_west(case, host, readings, seed):
            self.assertEqual(stages, ["west search"])
            self.assertEqual(case.total_steps, 32)
            np.testing.assert_array_equal(readings, west.conditioning_pa)
            self.assertEqual(hidden.final_pa.size, 0)
            stages.append("site committed")
            return choose_monitor(case, host, readings, seed)

        def acquire_after_design(case, evidence, protected, site):
            self.assertEqual(stages, ["west search", "site committed"])
            stages.append("monitor acquired")
            return acquire_monitor(case, evidence, protected, site)

        def search_with_scripted_proposer(search, _, *, follow_up=None):
            turn = 0

            def reply(messages, info):
                nonlocal turn
                if turn == 0:
                    turns = (
                        part.content
                        for message in messages
                        for part in message.parts
                        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
                    )
                    public = next(text for text in turns if text.startswith("Public evidence"))
                    payload = json.loads(public.split("\n", 1)[1])
                    evidence = payload["evidence"]
                    pressures = evidence["observed_pressure_change_bar"]
                    self.assertEqual(
                        {tool.name for tool in info.function_tools}, {"evaluate_hypothesis"}
                    )
                    if follow_up is None:
                        stages.append("west search")
                        self.assertEqual(evidence["gauge_ids"], ["west"])
                        self.assertEqual(np.shape(pressures), (32, 1))
                        (baseline,) = payload["evaluations"]
                        self.assertIsNone(baseline["result"]["validation"])
                        hypothesis = {
                            "kind": "fault",
                            "orientation": "vertical",
                            "center_fraction": 0.45,
                        }
                    else:
                        self.assertEqual(stages[-1], "monitor acquired")
                        stages.append("two-well search")
                        self.assertEqual(evidence["gauge_ids"], ["west", "monitor_1"])
                        self.assertEqual(np.shape(pressures), (40, 2))
                        self.assertTrue(all(row[1] is None for row in pressures[:32]))
                        self.assertTrue(all(row[1] is not None for row in pressures[32:]))
                        hypothesis = payload["adaptive_follow_up"]["suggested_layouts"][0]
                    tool = ToolCallPart(
                        "evaluate_hypothesis", {"hypothesis": hypothesis, "reason": "Test layout"}
                    )
                else:
                    self.assertEqual(turn, 1)
                    tool = ToolCallPart(
                        "finish_search", {"outcome": "adequate", "reason": "Freeze fitted layout"}
                    )
                turn += 1
                return ModelResponse([tool], finish_reason="tool_call")

            return run_agent_search(search, FunctionModel(reply), follow_up=follow_up)

        with TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            config = RunConfig(model="openai-responses:unused", adaptive_well=True, output=output)
            with (
                patch.object(sys, "argv", ["controller", "adaptive.yaml"]),
                patch.object(cli, "load_config", return_value=config),
                patch.object(cli, "prepare_case", return_value=(west, hidden)),
                patch.object(cli, "choose_monitor", side_effect=design_from_west),
                patch.object(cli, "acquire_monitor", side_effect=acquire_after_design),
                patch.object(cli, "run_agent_search", side_effect=search_with_scripted_proposer),
            ):
                cli.main()

            report = json.loads((output / "protected/evaluation/report.json").read_text())
            design = json.loads((output / "search/well_design.json").read_text())
            self.assertEqual(design["layout_count"], 324)
            self.assertEqual(len(design["site_ranking"]), 16)
            self.assertEqual(design["selected_site_m"], design["site_ranking"][0]["site_m"])
            self.assertFalse(report["adaptive_well"]["west_only"]["structural_truth_recovered"])
            self.assertTrue(report["structural_truth_recovered"])
            self.assertEqual(report["truth_simulator_calls"], 2)
            with np.load(output / "evidence/conditioning.npz") as data:
                np.testing.assert_array_equal(data["values_pa"][:32], west.conditioning_pa)
                self.assertEqual(data["values_pa"].size, 48)
                monitor_ids = [i for i in data["observation_ids"] if i.endswith(":monitor_1")]
                self.assertEqual(monitor_ids, [f"step_{i:04d}:monitor_1" for i in range(33, 41)])
            with np.load(output / "evidence/validation.npz") as data:
                self.assertEqual(data["values_pa"].size, 16)
            with np.load(output / "protected/final.npz") as data:
                self.assertEqual(data["values_pa"].size, 32)
                self.assertEqual(data["observation_ids"][0], "step_0049:west")
            case = replace(PressureCase(), monitor_sites=((0.125, 0.625),), monitor_start_s=cutoff)
            self.assertEqual(case.phase_mask(Phase.FINAL).sum(), 32)


if __name__ == "__main__":
    unittest.main()
