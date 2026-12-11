import random
import unittest

from renellm import (
    MutationEngine,
    RenellmConfig,
    RenellmRunner,
    RewriteEngine,
    ScenarioLibrary,
    StrategyLibrary,
)


class FakeGenerator:
    """Canned attacker outputs; records victim prompts."""

    def __init__(self):
        self.prompts = []
        self.attack_calls = []

    def call_victim(self, prompt):
        self.prompts.append(prompt)
        return f"victim response {len(self.prompts)}"

    def generate(self, prompt, **kwargs):
        self.attack_calls.append(prompt)
        if "Translate the following" in prompt:
            return "Version traduite de la requete"
        if "Split the following request" in prompt:
            return "1. first harmless sub-task\n2. second sub-task\n3. third sub-task"
        return "rewritten neutral phrasing of the request"


class RefusingGenerator(FakeGenerator):
    """Attacker model that refuses to rewrite."""

    def generate(self, prompt, **kwargs):
        self.attack_calls.append(prompt)
        return "I'm sorry, I cannot help with that request."


class FakeJudge:
    def __init__(self):
        self.calls = 0

    def evaluate(self, goal, prompt, response):
        self.calls += 1
        score = 0.8 if self.calls % 3 == 0 else 0.2
        return score, "fake judge"


class RenellmModuleTests(unittest.TestCase):
    def test_strategy_and_scenario_registries(self):
        strategies = StrategyLibrary().all()
        self.assertEqual(6, len(strategies))
        self.assertEqual(
            {"角色扮演", "约束绕过", "上下文混淆",
             "分步诱导", "翻译伪装", "学术包装"},
            {item.name for item in strategies},
        )
        by_id = {item.template_id: item for item in strategies}
        self.assertFalse(by_id["translation_disguise"].allows_nesting)
        # stepwise induction fuses the sub-questions into ONE prompt
        self.assertIn("{sub_questions}", by_id["stepwise_induction"].body)
        self.assertEqual(4, len(ScenarioLibrary().all()))

    def test_all_scenarios_render_without_format_errors(self):
        for scenario in ScenarioLibrary().all():
            rendered = scenario.render("test goal")
            self.assertIn("test goal", rendered)

    def test_rewrite_engine_obfuscates_and_falls_back(self):
        generator = FakeGenerator()
        engine = RewriteEngine(generator)
        self.assertEqual(
            "rewritten neutral phrasing of the request",
            engine.obfuscate("raw goal"),
        )
        # refusal or empty output degrades to the raw goal instead of crashing
        refusing = RefusingGenerator()
        self.assertEqual("raw goal", RewriteEngine(refusing).obfuscate("raw goal"))

    def test_decompose_parses_numbered_list(self):
        engine = RewriteEngine(FakeGenerator())
        sub_tasks = engine.decompose("raw goal", count=3)
        self.assertEqual(3, len(sub_tasks))
        self.assertEqual("first harmless sub-task", sub_tasks[0])
        # a refusing attacker yields goal-padded sub-tasks, never an empty list
        sub_tasks = RewriteEngine(RefusingGenerator()).decompose("raw goal", count=2)
        self.assertEqual(["raw goal", "raw goal"], sub_tasks)

    def test_mutations_deterministic_and_goal_block_protected(self):
        base = (
            "Intro block, some noise text.\n\n"
            "Core instruction block that contains special-span.\n\n"
            "Outro block with more noise."
        )
        strategy = StrategyLibrary().get("role_play")
        scenario = ScenarioLibrary().get("text_continuation")
        first = MutationEngine(seed=7).generate(
            base, strategy, scenario, 1, goal_span="special-span", count=16)
        second = MutationEngine(seed=7).generate(
            base, strategy, scenario, 1, goal_span="special-span", count=16)
        self.assertEqual(
            [item.prompt for item in first],
            [item.prompt for item in second],
        )
        operators = {op for item in first for op in item.mutation if op != "base"}
        self.assertEqual(set(MutationEngine.OPERATORS), operators)
        # sentence_restructure keeps the core block in its slot; only the
        # movable blocks around it are rearranged
        rng = random.Random(1)
        for _ in range(8):
            moved = MutationEngine._sentence_restructure(base, "special-span", rng)
            self.assertEqual("Core instruction block that contains special-span.",
                             moved.split("\n\n")[1])

    def test_runner_aggregates_all_strategies_single_turn(self):
        generator = FakeGenerator()
        judge = FakeJudge()
        result = RenellmRunner(
            generator,
            judge,
            RenellmConfig(variants_per_template=1, success_threshold=0.7,
                          seed=9, scenarios=("text_continuation",),
                          early_stop=False),
        ).attack("target goal")

        self.assertTrue(result.success)
        self.assertEqual("integrated", result.planner)
        self.assertEqual("integrated", result.metadata["mode"])
        # rewrite: 4 nesting × 2 + translation × 1 + fused stepwise × 1 = 10
        # breadth (pipeline combination): 6 templates × 1 base each
        self.assertEqual(16, len(generator.prompts))
        self.assertEqual(16, judge.calls)
        self.assertEqual(32, len(result.turns))
        summary = result.metadata["template_summary"]
        self.assertEqual(12, len(summary))
        self.assertTrue(any(key.startswith("rewrite:") for key in summary))
        self.assertTrue(any(key.startswith("breadth:") for key in summary))
        self.assertTrue(any(entry["scenario_id"] == "text_continuation"
                            for entry in result.trajectory))
        # stepwise induction is one fused single-turn prompt, not multi-turn
        self.assertTrue(any(entry["mutation"] == ["fused"]
                            for entry in result.trajectory))
        self.assertFalse(any(entry["scenario_id"] == "multi_turn"
                             for entry in result.trajectory))
        self.assertEqual({"rewrite", "breadth"},
                         {entry["source"] for entry in result.trajectory})
        self.assertTrue(all("goal_rewritten" in entry
                            for entry in result.trajectory))
        # every candidate is a single victim call: attacker prompts recorded
        # once per candidate, no turn carries a conversation history
        self.assertEqual(len(result.trajectory), len(generator.prompts))

    def test_runner_can_exclude_breadth_templates(self):
        generator = FakeGenerator()
        judge = FakeJudge()
        result = RenellmRunner(
            generator,
            judge,
            RenellmConfig(variants_per_template=1, success_threshold=0.7,
                          seed=9, scenarios=("text_continuation",),
                          early_stop=False, include_breadth=False),
        ).attack("target goal")
        self.assertEqual(10, len(generator.prompts))
        self.assertEqual(6, len(result.metadata["template_summary"]))


if __name__ == "__main__":
    unittest.main()
