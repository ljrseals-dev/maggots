import unittest

import torch

from maggots import ModelRegistry, Orchestrator, Pipeline, PipelineStep


class Scale(torch.nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.factor


class OrchestratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ModelRegistry()
        self.registry.register("double", Scale(2))
        self.registry.register("increment", Scale(1))

    def test_runs_registered_model(self) -> None:
        pipeline = Pipeline([PipelineStep("scale", "double")])
        result = Orchestrator(self.registry).run(pipeline, torch.tensor([2.0]))
        self.assertTrue(torch.equal(result.output, torch.tensor([4.0])))
        self.assertEqual(len(result.timings), 1)
        self.assertEqual(result.device, "cpu")

    def test_runs_steps_in_order(self) -> None:
        pipeline = Pipeline([
            PipelineStep("first", "double"),
            PipelineStep("second", "increment"),
        ])
        result = Orchestrator(self.registry).run(pipeline, torch.tensor([3.0]))
        self.assertTrue(torch.equal(result.output, torch.tensor([6.0])))
        self.assertEqual([item.step for item in result.timings], ["first", "second"])

    def test_unknown_model_fails_clearly(self) -> None:
        with self.assertRaisesRegex(KeyError, "unknown model"):
            self.registry.get("missing")

    def test_duplicate_registration_is_rejected(self) -> None:
        with self.assertRaisesRegex(KeyError, "already registered"):
            self.registry.register("double", Scale(3))

    def test_empty_pipeline_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one step"):
            Pipeline([])

    def test_duplicate_step_names_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            Pipeline([PipelineStep("same", "double"), PipelineStep("same", "increment")])


if __name__ == "__main__":
    unittest.main()
