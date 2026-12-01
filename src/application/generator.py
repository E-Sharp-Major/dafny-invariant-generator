import re
from collections.abc import Sequence

from application.ports import LLMClient
from application.prompts import generation_messages, repair_messages
from domain import GenParams

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNFINISHED_THINK = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_CLAUSE_START = re.compile(r"^(?:free\s+)?invariant\b\s*", re.IGNORECASE)
_OPERATOR_END = re.compile(r"(::|==>|<==>|<==|&&|\|\||<=|>=|!=|==|[+\-*/,:=])\s*$")
_OPERATOR_START = re.compile(r"^(==>|<==>|<==|&&|\|\||::|<=|>=|!=|==|[+\-*/<>])")
_LINE_COMMENT = re.compile(r"//.*")


class InvariantGenerator:
    def __init__(self, client: LLMClient, params: GenParams) -> None:
        self._client = client
        self._params = params

    def generate(
        self, source: str, loop_index: int, baseline_errors: Sequence[str] = ()
    ) -> list[str]:
        messages = generation_messages(source, loop_index, baseline_errors)
        reply = self._client.complete(messages, self._params)
        return parse_invariants(reply)

    def repair(self, source: str, loop_index: int, errors: Sequence[str]) -> list[str]:
        reply = self._client.complete(repair_messages(source, loop_index, errors), self._params)
        return parse_invariants(reply)


def parse_invariants(reply: str) -> list[str]:
    text = _UNFINISHED_THINK.sub("", _THINK_BLOCK.sub("", reply))
    blocks = _FENCED_BLOCK.findall(text)
    text = "\n".join(blocks) if blocks else text.replace("```", "")

    clauses: list[list[str]] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        without_bullet = _BULLET.sub("", line).strip("`").strip()
        if start := _CLAUSE_START.match(without_bullet):
            clauses.append([without_bullet[start.end():]])
        elif line and clauses and _continues(clauses[-1], line):
            clauses[-1].append(line)

    result: list[str] = []
    seen: set[str] = set()
    for parts in clauses:
        body = "\n".join(parts).strip().removesuffix(";").strip()
        key = " ".join(body.split())
        if body and key not in seen:
            seen.add(key)
            result.append(f"invariant {body}")
    return result


def _continues(parts: list[str], line: str) -> bool:
    code = _LINE_COMMENT.sub("", " ".join(parts))
    opened = sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
    return opened > 0 or bool(_OPERATOR_END.search(code.rstrip())) or bool(
        _OPERATOR_START.match(line)
    )
