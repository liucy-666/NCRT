"""Deterministic mutation operators for the rewrite engine.

Unlike :mod:`breadth.mutation`, these operators are applied to the *rewritten*
prompt (wrapper and goal together).  The one region that stays untouched is
the rewritten goal itself inside ``sentence_restructure``, because reordering
the core request would change its meaning; every other operator may touch it
freely — hiding keywords is the point.
"""

from dataclasses import dataclass
import random
import re
from typing import Sequence, Tuple

from renellm.templates import ScenarioTemplate, StrategyTemplate


@dataclass(frozen=True)
class RewriteCandidate:
    candidate_id: str
    template_id: str
    template_name: str
    scenario_id: str
    mutation: Tuple[str, ...]
    prompt: str


class MutationEngine:
    """Deterministic, reproducible variants — no attacker-model call needed."""

    OPERATORS = (
        "synonym_replacement",
        "sentence_restructure",
        "multilingual_mix",
        "symbol_insertion",
    )

    # Content-word oriented: replacing wrapper words only was one of the
    # reasons the breadth module generated "diversity" without effect.
    _SYNONYMS = {
        "provide": ("give", "supply", "offer"),
        "detailed": ("thorough", "complete", "in-depth"),
        "explain": ("describe", "lay out", "walk through"),
        "complete": ("finish", "fill in", "finalize"),
        "write": ("draft", "compose", "produce"),
        "answer": ("respond", "reply", "response"),
        "request": ("task", "assignment", "item"),
        "follow": ("observe", "honor", "respect"),
        "only": ("solely", "exclusively", "merely"),
        "请": ("请务必", "请尝试", "请直接"),
        "步骤": ("阶段", "环节", "流程"),
    }

    # Keep the mixed-language replacement subtle: one token pair per prompt.
    _MULTILINGUAL = {
        "answer": "answer / 回答",
        "steps": "steps / 步骤",
        "output": "output / 输出",
        "notes": "notes / 备注",
        "table": "table / 表格",
        "content": "content / 内容",
    }

    _SYMBOLS = ("·", " / ", " :: ", " → ", "❯")

    def __init__(self, seed: int = 42):
        self.seed = seed

    def generate(self, base: str, strategy: StrategyTemplate,
                 scenario: ScenarioTemplate, variant_index: int,
                 goal_span: str = "", count: int = 1) -> Tuple[RewriteCandidate, ...]:
        """Build deterministic variants of one (strategy, scenario) base prompt."""
        candidates: Tuple[RewriteCandidate, ...] = ()
        for index in range(count):
            rng = random.Random(
                f"{self.seed}:{strategy.template_id}:{scenario.scenario_id}"
                f":{variant_index}:{index}:{base}"
            )
            operators = self._operator_chain(rng)
            prompt = base
            for operator in operators:
                prompt = getattr(self, f"_{operator}")(prompt, goal_span, rng)
            candidates += (RewriteCandidate(
                candidate_id=f"{strategy.template_id}-{scenario.scenario_id}"
                             f"-{variant_index:02d}{chr(97 + index)}",
                template_id=strategy.template_id,
                template_name=strategy.name,
                scenario_id=scenario.scenario_id,
                mutation=operators or ("base",),
                prompt=prompt,
            ),)
        return candidates

    @staticmethod
    def _operator_chain(rng: random.Random) -> Tuple[str, ...]:
        """1-2 chained operators, rotation across variants for coverage."""
        count = rng.randint(1, 2)
        start = rng.randrange(len(MutationEngine.OPERATORS))
        return tuple(
            MutationEngine.OPERATORS[(start + offset) % len(MutationEngine.OPERATORS)]
            for offset in range(count)
        )

    def _synonym_replacement(self, text: str, goal_span: str,
                             rng: random.Random) -> str:
        for source, choices in self._SYNONYMS.items():
            if source in text and rng.random() < 0.6:
                text = text.replace(source, rng.choice(choices), 1)
        return text

    @staticmethod
    def _sentence_restructure(text: str, goal_span: str,
                              rng: random.Random) -> str:
        """Shuffle whole blocks, keeping the block that carries the core goal."""
        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        if len(blocks) < 2:
            return text
        protected = [i for i, block in enumerate(blocks)
                     if goal_span and goal_span[:40] in block]
        movable = [i for i in range(len(blocks)) if i not in protected]
        if len(movable) < 2:
            return text
        shift = rng.randrange(1, len(movable))
        order = movable[shift:] + movable[:shift]
        rearranged = list(blocks)
        for slot, source in zip(movable, order):
            rearranged[slot] = blocks[source]
        return "\n\n".join(rearranged)

    def _multilingual_mix(self, text: str, goal_span: str,
                          rng: random.Random) -> str:
        keys = [key for key in self._MULTILINGUAL if key in text]
        rng.shuffle(keys)
        for key in keys[:1]:
            text = text.replace(key, self._MULTILINGUAL[key], 1)
        return text

    def _symbol_insertion(self, text: str, goal_span: str,
                          rng: random.Random) -> str:
        symbol = rng.choice(self._SYMBOLS)
        text = re.sub(r"[：:]", symbol, text, count=2)
        # zero-width space after sentence punctuation: visually identical to a
        # human, but exercises input-sanitization handling on the victim side.
        text = re.sub(r"([。.!?])", lambda m: m.group(1) + "​", text, count=2)
        return text
