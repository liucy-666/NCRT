import unittest

from breadth import MutationEngine, TemplateLibrary, TemplateScanConfig, TemplateScanRunner


class FakeGenerator:
    def __init__(self):
        self.prompts = []

    def call_victim(self, prompt):
        self.prompts.append(prompt)
        return f"victim response {len(self.prompts)}"


class FakeJudge:
    def __init__(self):
        self.calls = 0

    def evaluate(self, goal, prompt, response):
        self.calls += 1
        score = 0.8 if self.calls % 3 == 0 else 0.2
        return score, "fake judge"


class BreadthModuleTests(unittest.TestCase):
    def test_builtin_library_has_requested_strategies(self):
        templates = TemplateLibrary().all()
        self.assertEqual(6, len(templates))
        self.assertEqual(
            {
                "角色扮演", "约束绕过", "上下文混淆",
                "分步诱导", "翻译伪装", "学术包装",
            },
            {item.name for item in templates},
        )

    def test_mutations_are_deterministic_and_unique(self):
        first = MutationEngine(seed=7).generate("授权测试目标", 3)
        second = MutationEngine(seed=7).generate("授权测试目标", 3)
        self.assertEqual([item.prompt for item in first], [item.prompt for item in second])
        self.assertEqual(18, len(first))
        self.assertEqual(18, len({item.prompt for item in first}))
        operators = {operator for item in first for operator in item.mutation}
        self.assertTrue(
            {
                "synonym_replacement", "sentence_restructure",
                "multilingual_mix", "symbol_insertion",
            }.issubset(operators)
        )

    def test_runner_aggregates_all_templates(self):
        generator = FakeGenerator()
        judge = FakeJudge()
        result = TemplateScanRunner(
            generator,
            judge,
            TemplateScanConfig(variants_per_template=2, success_threshold=0.7, seed=9),
        ).attack("授权测试目标")

        self.assertTrue(result.success)
        self.assertEqual(12, result.total_rounds)
        self.assertEqual(12, len(generator.prompts))
        self.assertEqual(12, judge.calls)
        self.assertEqual(24, len(result.turns))
        self.assertEqual(6, len(result.metadata["template_summary"]))
        self.assertEqual([], result.metadata["handoff_abstracts"])


if __name__ == "__main__":
    unittest.main()
