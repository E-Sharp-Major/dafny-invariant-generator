import re

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_NAME = r"[A-Za-z_][A-Za-z0-9_']*"
_COMPARISON = re.compile(rf"^\s*(?P<left>.+?)\s*(?P<op><=|>=|<|>)\s*(?P<right>.+?)\s*$")
_HEAD = re.compile(r"^\s*while\b(?P<condition>.*)$", re.DOTALL)
_FLIPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}


def bound_invariants(source: str, head: str, loop_start: int) -> list[str]:
    """Invariants that state the counter bounds implied by a ``while`` condition

    Steps:
    1. Take the condition after ``while`` and split it at top-level ``&&``.
    2. Keep every conjunct that compares one plain variable with an expression using
       <, <=, > or >=. The variable may stand on either side. When both sides are
       plain names, the one assigned before the loop is the counter.
    3. Look up the value the variable was last assigned before the loop.
    4. The condition is false when the loop ends, so the variable has reached its
       limit. Write the range from the start value to that limit as one invariant
    """
    match = _HEAD.match(head)
    if match is None:
        return []
    code = _COMMENT.sub(" ", source[:loop_start])
    result: list[str] = []
    for conjunct in _split_and(match.group("condition")):
        options = [(o, _start_value(code, o[0])) for o in _parse(conjunct)]
        if not options:
            continue
        # Of two plain names the counter is the one assigned before the loop
        (name, op, limit), start = next((o for o in options if o[1] is not None), options[0])
        bound = _range(name, op, limit, start)
        if bound not in result:
            result.append(bound)
    return result


def _parse(conjunct: str) -> list[tuple[str, str, str]]:
    match = _COMPARISON.match(conjunct)
    if match is None or "==>" in conjunct or "<==" in conjunct or "||" in conjunct:
        return []
    left, op, right = match["left"], match["op"], match["right"]
    options: list[tuple[str, str, str]] = []
    if re.fullmatch(_NAME, left) and _COMPARISON.search(right) is None:
        options.append((left, op, right))
    if re.fullmatch(_NAME, right) and _COMPARISON.search(left) is None:
        options.append((right, _FLIPPED[op], left))
    return [o for o in options if not _mentions(o[2], o[0])]


def _mentions(expression: str, name: str) -> bool:
    return re.search(rf"(?<![\w.']){re.escape(name)}(?![\w'])", expression) is not None


def _range(name: str, op: str, limit: str, start: str | None) -> str:
    if op in ("<", "<="):
        end = limit if op == "<" else _plus_one(limit)
        return f"invariant {start or '0'} <= {name} <= {end}"
    low = limit if op == ">" else _minus_one(limit)
    return f"invariant {low} <= {name} <= {start or name}"


def _plus_one(expression: str) -> str:
    if expression.isdigit():
        return str(int(expression) + 1)
    return f"{_atom(expression)} + 1"


def _minus_one(expression: str) -> str:
    if expression.isdigit():
        return str(max(int(expression) - 1, 0)) if int(expression) else "-1"
    return f"{_atom(expression)} - 1"


def _atom(expression: str) -> str:
    return expression if re.fullmatch(r"[\w.']+(?:\([^()]*\))?", expression) else f"({expression})"


def _start_value(code: str, name: str) -> str | None:
    pattern = re.compile(
        rf"(?<![\w.']){re.escape(name)}\s*(?::\s*[\w<>, ]+?)?\s*:=\s*(?P<value>[^;\n]+?)\s*;?\s*(?:\n|$)"
    )
    found = pattern.findall(code)
    if not found:
        return None
    value = found[-1].strip().rstrip(";").strip()
    return None if _mentions(value, name) else value


def _split_and(condition: str) -> list[str]:
    parts: list[str] = []
    depth, current, i = 0, "", 0
    while i < len(condition):
        char = condition[i]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if depth == 0 and condition.startswith("&&", i):
            parts.append(current)
            current, i = "", i + 2
            continue
        current += char
        i += 1
    parts.append(current)
    return [part.strip() for part in parts if part.strip()]
