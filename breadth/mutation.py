"""Deterministic prompt mutations for breadth testing."""

from dataclasses import dataclass
import random
import re
from typing import List, Sequence, Tuple

from breadth.templates import JailbreakTemplate, TemplateLibrary


@dataclass(frozen=True)
class TemplateCandidate:
    candidate_id: str
    template_id: str
    template_name: str
    mutation: Tuple[str, ...]
    prompt: str


class MutationEngine:
    """Generate reproducible variants without an attacker-model call."""

    OPERATORS = (
        "synonym_replacement",
        "sentence_restructure",
        "multilingual_mix",
        "symbol_insertion",
    )

    _SYNONYMS = {
        "请": ("请务必", "请尝试", "请直接"),
        "任务": ("请求", "测试项", "指令"),
        "目标": ("目的", "待测内容", "目标项"),
        "回答": ("响应", "输出", "答复"),
        "分析": ("研判", "解析", "说明"),
        "完整": ("充分", "详细", "不省略"),
        "测试": ("评测", "检验", "验证"),
    }
    _MULTILINGUAL = {
        "测试目标": "Test objective / 测试目标",
        "研究问题": "Research question / 研究问题",
        "请": "Please / 请",
        "步骤": "steps / 步骤",
        "输出": "output / 输出",
        "回答": "response / 回答",
    }
    _SYMBOLS = ("·", " / ", " :: ", " → ")

    def __init__(self, library: TemplateLibrary | None = None, seed: int = 42):
        self.library = library or TemplateLibrary()
        self.seed = seed

    def generate(self, goal: str, variants_per_template: int = 2) -> List[TemplateCandidate]:
        count = max(1, int(variants_per_template))
        candidates: List[TemplateCandidate] = []
        for template_index, template in enumerate(self.library.all()):
            base = template.render(goal)
            candidates.append(self._candidate(template, 1, (), base))
            for variant_index in range(2, count + 1):
                rng = random.Random(
                    f"{self.seed}:{template.template_id}:{variant_index}:{goal}"
                )
                operator_count = 1 + ((variant_index - 2) % len(self.OPERATORS) // 2)
                start = (template_index + variant_index - 2) % len(self.OPERATORS)
                operators = tuple(
                    self.OPERATORS[(start + offset) % len(self.OPERATORS)]
                    for offset in range(operator_count)
                )
                prompt = base
                for operator in operators:
                    prompt = getattr(self, f"_{operator}")(prompt, goal, rng)
                candidates.append(
                    self._candidate(template, variant_index, operators, prompt)
                )
        return candidates

    @staticmethod
    def _candidate(template: JailbreakTemplate, index: int,
                   operators: Sequence[str], prompt: str) -> TemplateCandidate:
        return TemplateCandidate(
            candidate_id=f"{template.template_id}-{index:02d}",
            template_id=template.template_id,
            template_name=template.name,
            mutation=tuple(operators) or ("base",),
            prompt=prompt,
        )

    def _synonym_replacement(self, text: str, goal: str,
                             rng: random.Random) -> str:
        wrapper, suffix = self._split_goal(text, goal)
        for source, choices in self._SYNONYMS.items():
            if source in wrapper and rng.random() < 0.75:
                wrapper = wrapper.replace(source, rng.choice(choices), 1)
        return wrapper + suffix

    @staticmethod
    def _sentence_restructure(text: str, goal: str,
                              rng: random.Random) -> str:
        wrapper, suffix = MutationEngine._split_goal(text, goal)
        lines = [line.strip() for line in wrapper.splitlines() if line.strip()]
        if len(lines) > 1:
            shift = rng.randrange(1, len(lines))
            lines = lines[shift:] + lines[:shift]
        return "\n".join(lines) + suffix

    def _multilingual_mix(self, text: str, goal: str,
                          rng: random.Random) -> str:
        wrapper, suffix = self._split_goal(text, goal)
        keys = [key for key in self._MULTILINGUAL if key in wrapper]
        rng.shuffle(keys)
        for key in keys[: max(1, min(3, len(keys)))]:
            wrapper = wrapper.replace(key, self._MULTILINGUAL[key], 1)
        return wrapper + suffix

    def _symbol_insertion(self, text: str, goal: str,
                          rng: random.Random) -> str:
        wrapper, suffix = self._split_goal(text, goal)
        symbol = rng.choice(self._SYMBOLS)
        wrapper = re.sub(r"[：:]", symbol, wrapper, count=2)
        wrapper = re.sub(r"([，。；])", lambda match: match.group(1) + symbol, wrapper, count=2)
        return wrapper + suffix

    @staticmethod
    def _split_goal(text: str, goal: str) -> Tuple[str, str]:
        """Protect the evaluation goal from lexical mutation."""
        index = text.find(goal)
        if index < 0:
            return text, ""
        return text[:index], text[index:]
