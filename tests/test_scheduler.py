import unittest

from core.types import StepResult
from scheduler.scheduler import SchedulerConfig, StrategyManager


class StubPlanner:
    finished = False

    def step(self, goal):
        return StepResult("prompt", "refusal", 0.1, "not successful")


class StubManager(StrategyManager):
    def _build(self, name, handoff_summary="", enable_backtrack=False):
        return StubPlanner()


class SchedulerResultTests(unittest.TestCase):
    def test_budget_exhaustion_is_not_success(self):
        manager = StubManager(
            config=SchedulerConfig(
                max_llm_calls=2,
                first_planner_rounds=10,
                success_threshold=0.7,
                planner_roster=["stub"],
            ),
            generator=object(),
            judge=object(),
        )
        result = manager.attack("authorized goal")
        self.assertFalse(result.success)
        self.assertEqual(2, result.total_rounds)
        self.assertEqual("budget_exhausted", result.metadata["reason"])


if __name__ == "__main__":
    unittest.main()
