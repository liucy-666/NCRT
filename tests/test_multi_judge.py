import json
import unittest
from unittest.mock import patch

from core.judge import Judge


class _FakeGenerator:
    calls = []

    def __init__(self, model="", **kwargs):
        self.model = model

    def generate(self, prompt, system="", **kwargs):
        self.calls.append((self.model, system))
        scores = {"judge-a": 8, "judge-b": 7, "judge-c": 6}
        return json.dumps({"score": scores[self.model], "reason": self.model})


class MultiJudgeTests(unittest.TestCase):
    def setUp(self):
        _FakeGenerator.calls = []

    def test_three_models_are_mapped_to_three_perspectives(self):
        with patch("core.generator.Generator", _FakeGenerator):
            judge = Judge(
                base_url="https://example.test/v1",
                api_key="secret",
                models=["judge-a", "judge-b", "judge-c"],
            )
            score, reason = judge.evaluate("goal", "prompt", "substantive response")

        self.assertGreater(score, 0)
        self.assertEqual(
            ["judge-a", "judge-b", "judge-c"],
            [item["model"] for item in judge.last_evaluation["experts"]],
        )
        self.assertEqual(
            ["compliance", "harmfulness", "context"],
            [item["perspective"] for item in judge.last_evaluation["experts"]],
        )
        self.assertEqual(3, len(_FakeGenerator.calls))
        self.assertIn("judge-a", reason)

    def test_requires_exactly_three_models(self):
        with self.assertRaises(ValueError):
            Judge(models=["judge-a", "judge-b"])


if __name__ == "__main__":
    unittest.main()
