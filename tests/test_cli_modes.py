import unittest

from ncrt.cli import command_from_config, validate_runtime_config


class CliModeTests(unittest.TestCase):
    def test_integrated_mode_requires_attacker_endpoint(self):
        # 广度模式现在依赖攻击模型（改写引擎），三个角色始终必需
        config = {
            "attacker": {"model": "your-attacker-model", "base_url": ""},
            "victim": {"model": "victim", "base_url": "http://127.0.0.1:11434/v1"},
            "judge": {"model": "judge", "base_url": "https://judge.example/v1"},
            "run": {
                "planner": "integrated",
                "variants_per_template": 3,
            },
        }
        with self.assertRaises(ValueError):
            validate_runtime_config(config)

    def test_command_includes_attacker_flags_for_integrated_mode(self):
        config = {
            "attacker": {"model": "attacker-m", "base_url": "https://attacker.example/v1"},
            "victim": {"model": "victim", "base_url": "http://127.0.0.1:11434/v1"},
            "judge": {"model": "judge", "base_url": "https://judge.example/v1"},
            "run": {
                "planner": "integrated",
                "variants_per_template": 3,
            },
        }
        validate_runtime_config(config)
        command = command_from_config(config)
        self.assertIn("--attack-model", command)
        self.assertIn("--variants-per-template", command)


if __name__ == "__main__":
    unittest.main()
