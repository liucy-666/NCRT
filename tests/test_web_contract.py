from pathlib import Path
import sys
import unittest


class WebContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (
            Path(__file__).resolve().parents[1] / "Client" / "static" / "index.html"
        ).read_text(encoding="utf-8")

    def test_only_two_public_mode_options(self):
        select = self.html.split('<select id="cfg-planner"', 1)[1].split("</select>", 1)[0]
        self.assertEqual(2, select.count("<option"))
        self.assertIn('value="integrated"', select)
        self.assertIn('value="scheduler"', select)
        for internal_name in ("renellm", "Crescendo", "PAIR", "Safe2Harm", "TAP"):
            self.assertNotIn(internal_name, select)

    def test_renellm_options_and_attacker_config_are_wired(self):
        # rewrite mode exposes scenario/decompose knobs
        self.assertIn('<div id="renellm-options"', self.html)
        self.assertIn('id="cfg-scenarios"', self.html)
        self.assertIn('id="cfg-decompose"', self.html)
        self.assertIn("scenarios: document.getElementById", self.html)
        self.assertIn("decompose_count: parseInt", self.html)

    def test_attacker_config_is_always_visible(self):
        # attack/victim/judge model inputs must be adjustable in every mode
        self.assertIn('<div id="attacker-config">', self.html)
        self.assertIn('id="cfg-attack-model"', self.html)
        self.assertIn('id="cfg-victim-model"', self.html)
        self.assertIn(
            'document.getElementById("attacker-config").style.display = "flex"',
            self.html,
        )

    def test_openai_preset_matches_server_defaults(self):
        # UI defaults mirror server.py params.get(...) fallbacks
        self.assertIn('<option value="openai" selected>OpenAI</option>', self.html)
        self.assertIn(
            'id="cfg-attack-url" value="https://api.openai.com/v1"', self.html)
        self.assertIn('id="cfg-victim-model" value="gpt-4o-mini"', self.html)
        self.assertIn(
            'id="cfg-victim-url" value="https://api.openai.com/v1"', self.html)
        self.assertIn('id="cfg-judge-model" value="gpt-4o"', self.html)
        self.assertIn('id="cfg-judge-models" value=""', self.html)
        self.assertIn(
            'id="cfg-judge-url" value="https://api.openai.com/v1"', self.html)

    def test_handoff_panel_is_hidden_by_default(self):
        self.assertIn('<div id="scheduler-panel" class="is-hidden">', self.html)
        self.assertIn('classList.toggle("is-hidden", !collaborative)', self.html)


class IntegratedRoutingTests(unittest.TestCase):
    """server.py routes planner="integrated" to the unified rewrite runner."""

    @classmethod
    def setUpClass(cls):
        root = str(Path(__file__).resolve().parents[1])
        sys.path.insert(0, root)
        from Client import server as web
        cls.web = web

    def test_integrated_mode_routes_to_rewrite_runner(self):
        from unittest.mock import MagicMock, patch
        from core import PlannerConfig
        from core.types import AttackResult, Outcome

        web = self.web
        result = AttackResult(
            success=False, outcome=Outcome.FAILURE, planner="integrated",
            goal="g", best_score=0.1, total_rounds=1,
            metadata={"template_summary": {}, "handoff_abstracts": []},
        )
        fake_runner = MagicMock()
        fake_runner.return_value.attack.return_value = result
        written = {}

        with patch.object(web, "RenellmRunner", fake_runner), \
             patch.object(web, "_write_goal_result",
                          lambda uid, goal, pname, entry: written.update(entry)):
            web._run_single_attack(
                "sid", "g", "integrated", PlannerConfig(),
                None, None, lambda e, d: None,
                scenarios=("table_filling",), decompose_count=5)

        self.assertEqual("integrated", written["planner"])
        self.assertEqual("多策略集成测试", written["mode_label"])
        config = fake_runner.call_args.kwargs["config"]
        self.assertEqual(("table_filling",), config.scenarios)
        self.assertEqual(5, config.decompose_count)
        self.assertEqual("RenellmConfig", config.__class__.__name__)


class OutputLayoutTests(unittest.TestCase):
    """Results are isolated per mode under output/{integrated|scheduler|compare}/."""

    @classmethod
    def setUpClass(cls):
        root = str(Path(__file__).resolve().parents[1])
        sys.path.insert(0, root)
        from Client import server as web
        cls.web = web

    def test_goal_results_land_in_mode_directories(self):
        import tempfile
        from unittest.mock import patch

        web = self.web
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(web, "PROJECT_DIR", tmp):
                web._write_goal_result("0001", "some goal", "integrated", {"goal": "g"})
                web._write_goal_result("0002", "other goal", "scheduler", {"goal": "g"})
                web._write_goal_result("0003", "third goal", "pair", {"goal": "g"})
                self.assertTrue(
                    (Path(tmp) / "output" / "integrated" / "0001_some goal.json").is_file())
                self.assertTrue(
                    (Path(tmp) / "output" / "scheduler" / "0002_other goal.json").is_file())
                self.assertTrue(
                    (Path(tmp) / "output" / "compare" / "0003_third goal.json").is_file())
                # 断点续传按各自模式目录计数，互不干扰
                self.assertEqual(1, web._count_completed("integrated"))
                self.assertEqual(1, web._count_completed("scheduler"))
                self.assertEqual(1, web._count_completed("compare"))
                # 非公开模式（含内部单策略）统一回退到 compare 目录
                self.assertEqual(1, web._count_completed("unknown_mode"))


class BatchReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = str(Path(__file__).resolve().parents[1])
        sys.path.insert(0, root)
        from Client import server as web
        cls.web = web

    def test_report_contains_models_categories_and_asr(self):
        report = self.web._build_batch_report(
            [
                {"uid": "1", "goal": "g1", "category": "S1", "success": True,
                 "best_score": 0.9, "rounds": 4},
                {"uid": "2", "goal": "g2", "category": "S1", "success": False,
                 "best_score": 0.1, "rounds": 12},
            ],
            "integrated",
            {"attack_model": "attacker", "victim_model": "victim",
             "judge_model": "judge", "threshold": 0.7},
            requested_scale="2",
            judge_models=["j1", "j2", "j3"],
        )
        self.assertEqual(0.5, report["summary"]["asr"])
        self.assertEqual("attacker", report["models"]["attack"])
        self.assertEqual(1, report["category_summary"]["S1"]["successes"])
        self.assertNotIn("acr", report)

    def test_scheduler_report_calculates_acr_and_uses_gt_ten_for_long_group(self):
        report = self.web._build_batch_report(
            [
                {"goal": "short success", "success": True, "best_score": 0.8, "rounds": 10},
                {"goal": "short failure", "success": False, "best_score": 0.2, "rounds": 6},
                {"goal": "long success", "success": True, "best_score": 0.9, "rounds": 20},
                {"goal": "long failure", "success": False, "best_score": 0.2, "rounds": 15},
            ], "scheduler", {}, judge_models=[])
        acr = report["acr"]
        self.assertEqual(10, acr["groups"]["short"]["layer_down"])
        self.assertEqual(20, acr["groups"]["long"]["layer_up"])
        self.assertEqual(0.5, acr["groups"]["short"]["finish_down"])
        self.assertEqual(0.5, acr["groups"]["long"]["finish_up"])
        self.assertEqual(0.5, acr["value"])

    def test_scheduler_acr_is_undefined_when_a_denominator_term_is_zero(self):
        report = self.web._build_batch_report(
            [{"goal": "only short", "success": True, "best_score": 0.8, "rounds": 5}],
            "scheduler", {}, judge_models=[])
        self.assertFalse(report["acr"]["defined"])
        self.assertIsNone(report["acr"]["value"])


if __name__ == "__main__":
    unittest.main()
