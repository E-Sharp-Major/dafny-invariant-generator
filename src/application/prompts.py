from collections.abc import Sequence

from application.dafny_source import ANNOTATION, apply_invariants, find_annotated_loops
from application.loop_bounds import bound_invariants
from domain import Message

THIS_LOOP = "THIS LOOP"

SYSTEM_PROMPT = f"""You are an expert in Dafny and formal verification.

Your task is to write loop invariants for one loop of a Dafny program.

Requirements:
- Write invariants only for the loop marked {THIS_LOOP}, other marked loops are handled separately
- Do not modify the program and do not write preconditions, postconditions, assertions, lemmas or decreases clauses
- Each invariant must be valid Dafny syntax and type-correct, equality is written ==
- Invariants must hold before the first iteration and after every iteration
- Invariants must be strong enough to prove the method's postconditions
- Rules written by the program's author next to the loop take priority over everything else
- Do not write unnecessary or redundant invariants

Common rules:
- Bounds: the loop condition is false when the loop ends, so a counter reaches its limit. For `while i < n` write `0 <= i <= n`, never `i < n` or `i <= n - 1`
- One property per `invariant` line: write the bounds of a counter as their own line, and do not join unrelated properties with && or put them after an implication such as `0 <= i < n ==> ...`, because when the loop ends the guard is false and the implication proves nothing
- Order matters: an invariant may only use expressions that are well-defined given the invariants listed before it, so put bounds on loop variables and indices first, then properties that index arrays or sequences
- Only use variables that already have a value before the loop, a returned variable that is assigned after the loop cannot appear in an invariant
- A variable that changes in the loop body is not constant, so never claim `r == a[0]` for it, describe it relative to the part already processed
- Describe the processed part with quantifiers over the counter, for example `forall k :: 0 <= k < i ==> r <= a[k]`, because each postcondition about the whole array becomes this statement about the prefix
- Check every invariant against the initial values of the variables, it must be true on entry
- At the first iteration the processed prefix is empty (`a[..0]`), so a claim that something exists in it (`r in a[..i]`, `exists k :: 0 <= k < i && ...`) is false on entry, write it as `0 < i ==> ...`. A `forall` over the prefix is true for an empty prefix
- Do not index with i - 1 or i + 1 unless an earlier invariant keeps that index in range
- Answer with the invariant clauses only, one `invariant ...` clause per line, without comments, explanations or Markdown code blocks"""

GENERATION_PROMPT = f"""Write the loop invariants for the loop marked {THIS_LOOP} in the following Dafny program.

BEGIN DAFNY
{{source}}
END DAFNY"""

BASELINE_PROMPT = """

Before any invariants were added to the annotated loops, Dafny reported:

{errors}

These errors show what the invariants have to help prove."""

BOUNDS_PROMPT = f"""

The condition of the loop marked {THIS_LOOP} fixes the bounds of its counter. Start your list with {{these}}:
{{bounds}}"""

RULES_PROMPT = f"""

Rules from the author of the program for the loop marked {THIS_LOOP}, follow them exactly:
{{rules}}"""

REJECTED_PROMPT = """

These invariants from your previous answer were discarded because they break the author's rules, do not write them again:

{rejected}"""

TRIED_PROMPT = """

These invariant lists were already tried for this loop and Dafny rejected them, write a different one:

{tried}"""

REPAIR_PROMPT = f"""The loop marked {THIS_LOOP} in the following Dafny program has the invariants shown, in this order, and Dafny reports errors.

BEGIN DAFNY
{{source}}
END DAFNY

Dafny reported:

{{errors}}

Write the complete corrected list of invariants for the loop marked {THIS_LOOP}. Return every invariant, in the order they must appear, replacing the current ones."""


def generation_messages(
    source: str, loop_index: int, baseline_errors: Sequence[str] = ()
) -> list[Message]:
    prompt = GENERATION_PROMPT.format(source=_prepare(source, loop_index, strip=True))
    if baseline_errors:
        prompt += BASELINE_PROMPT.format(errors="\n\n".join(baseline_errors))
    prompt += _bounds_section(source, loop_index)
    prompt += _rules_section(source, loop_index)
    return [Message("system", SYSTEM_PROMPT), Message("user", prompt)]


def repair_messages(
    source: str,
    loop_index: int,
    errors: Sequence[str],
    tried: Sequence[Sequence[str]] = (),
    rejected: Sequence[str] = (),
) -> list[Message]:
    prompt = REPAIR_PROMPT.format(
        source=_prepare(source, loop_index, strip=False),
        errors="\n\n".join(errors),
    )
    prompt += _bounds_section(source, loop_index)
    prompt += _rules_section(source, loop_index)
    if rejected:
        prompt += REJECTED_PROMPT.format(rejected="\n".join(rejected))
    if tried:
        groups = ["\n".join(clauses) for clauses in tried if clauses]
        prompt += TRIED_PROMPT.format(tried="\n\n".join(groups))
    return [Message("system", SYSTEM_PROMPT), Message("user", prompt)]


def rules_of(source: str, loop_index: int) -> list[str]:
    loop = _loop(source, loop_index)
    rules = list(loop.hints)
    if loop.forbidden:
        names = ", ".join(f"`{name}`" for name in loop.forbidden)
        rules.append(f"Never mention these variables in an invariant: {names}")
    return rules


def _bounds_section(source: str, loop_index: int) -> str:
    loop = _loop(source, loop_index)
    bounds = bound_invariants(source, loop.head, loop.keyword_start)
    if not bounds:
        return ""
    return BOUNDS_PROMPT.format(
        these="this invariant" if len(bounds) == 1 else "these invariants", bounds="\n".join(bounds)
    )


def _rules_section(source: str, loop_index: int) -> str:
    rules = rules_of(source, loop_index)
    if not rules:
        return ""
    return RULES_PROMPT.format(rules="\n".join(f"- {rule}" for rule in rules))


def _loop(source: str, loop_index: int):
    loops = find_annotated_loops(source)
    if not 0 <= loop_index < len(loops):
        raise IndexError(f"loop index {loop_index} out of range, found {len(loops)} annotated loops")
    return loops[loop_index]


def _prepare(source: str, loop_index: int, strip: bool) -> str:
    loops = find_annotated_loops(source)
    _loop(source, loop_index)
    if strip:
        kept = [list(loop.invariants) if i != loop_index else [] for i, loop in enumerate(loops)]
        source = apply_invariants(source, kept)
    return _mark(source, loop_index)


def _mark(source: str, loop_index: int) -> str:
    match = list(ANNOTATION.finditer(source))[loop_index]
    end = match.end() - 1 if source[match.end() - 1] == "\r" else match.end()
    return f"{source[:end]}  <-- {THIS_LOOP}{source[end:]}"
