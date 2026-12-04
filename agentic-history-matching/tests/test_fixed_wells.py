"""Check that the fixed-well script preserves the original experiment."""

import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

import run_fixed_wells


class FixedWellsTest(unittest.TestCase):
    def test_original_wells_and_band_search(self) -> None:
        turns = 0

        def reply(messages, info):
            nonlocal turns
            if turns == 0:
                prompt = next(
                    part.content
                    for message in messages
                    for part in message.parts
                    if isinstance(part, UserPromptPart)
                    and isinstance(part.content, str)
                    and part.content.startswith("Public evidence")
                )
                payload = json.loads(prompt.split("\n", 1)[1])
                evidence = payload["evidence"]
                self.assertEqual(evidence["gauge_ids"], ["west", "east", "south", "north"])
                self.assertEqual(np.shape(evidence["observed_pressure_change_bar"]), (32, 4))
                self.assertEqual(evidence["hypothesis_grammar"]["kinds"], ["band"])
                (baseline,) = payload["evaluations"]
                self.assertEqual(baseline["hypothesis"], {"kind": "homogeneous"})
                self.assertEqual(baseline["result"]["simulator_calls"], 250)
                self.assertEqual(
                    {tool.name for tool in info.function_tools}, {"evaluate_hypothesis"}
                )
                action = ToolCallPart(
                    "evaluate_hypothesis",
                    {
                        "hypothesis": {
                            "kind": "band",
                            "orientation": "vertical",
                            "center_fraction": 0.65,
                            "width_fraction": 0.10,
                        },
                        "reason": "Test a vertical band",
                    },
                )
            else:
                self.assertEqual(turns, 1)
                action = ToolCallPart(
                    "finish_search", {"outcome": "adequate", "reason": "Freeze the fitted band"}
                )
            turns += 1
            return ModelResponse([action], finish_reason="tool_call")

        with TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with redirect_stderr(StringIO()):
                run_fixed_wells.main(model=FunctionModel(reply), output=output)

            selection = json.loads((output / "search/selection.json").read_text())
            report = json.loads((output / "protected/evaluation/report.json").read_text())
            selected_id = selection["selected_candidate_id"]
            self.assertEqual(selection["validation_ranking"][0], selected_id)
            self.assertEqual(selection["selected_family"], "vertical_band")
            self.assertEqual(selection["simulator_calls"], 500)
            self.assertEqual(selection["model_calls"], 2)
            self.assertTrue(report["structural_truth_recovered"])
            with np.load(output / "evidence/validation.npz") as data:
                self.assertEqual(data["values_pa"].size, 64)
                self.assertEqual(data["observation_ids"][0], "step_0033:west")
            with np.load(output / "protected/final.npz") as data:
                self.assertEqual(data["values_pa"].size, 64)
                self.assertEqual(data["observation_ids"][0], "step_0049:west")
            with np.load(output / "search" / selected_id / "posterior.npz") as data:
                np.testing.assert_array_equal(
                    data["parameter_names"], ["log_background_md", "logit_band_ratio"]
                )
