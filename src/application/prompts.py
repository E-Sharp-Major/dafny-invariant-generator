from collections.abc import Sequence

from application.dafny_source import ANNOTATION, apply_invariants, find_annotated_loops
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
- Order matters: an invariant may only use expressions that are well-defined given the invariants listed before it, so put bounds on loop variables and indices first, then properties that index arrays or sequences
- Do not write unnecessary or redundant invariants
- Use quantified expressions for properties of the elements processed so far
- Answer with the invariant clauses only, one `invariant ...` clause per line, without explanations or Markdown code blocks"""

GENERATION_PROMPT = f"""Write the loop invariants for the loop marked {THIS_LOOP} in the following Dafny program.

BEGIN DAFNY
{{source}}
END DAFNY"""

BASELINE_PROMPT = """

Before any invariants were added to the annotated loops, Dafny reported:

{errors}

These errors show what the invariants have to help prove."""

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
    return [Message("system", SYSTEM_PROMPT), Message("user", prompt)]


def repair_messages(source: str, loop_index: int, errors: Sequence[str]) -> list[Message]:
    prompt = REPAIR_PROMPT.format(
        source=_prepare(source, loop_index, strip=False),
        errors="\n\n".join(errors),
    )
    return [Message("system", SYSTEM_PROMPT), Message("user", prompt)]


def _prepare(source: str, loop_index: int, strip: bool) -> str:
    loops = find_annotated_loops(source)
    if not 0 <= loop_index < len(loops):
        raise IndexError(f"loop index {loop_index} out of range, found {len(loops)} annotated loops")
    if strip:
        kept = [list(loop.invariants) if i != loop_index else [] for i, loop in enumerate(loops)]
        source = apply_invariants(source, kept)
    return _mark(source, loop_index)


def _mark(source: str, loop_index: int) -> str:
    match = list(ANNOTATION.finditer(source))[loop_index]
    end = match.end() - 1 if source[match.end() - 1] == "\r" else match.end()
    return f"{source[:end]}  <-- {THIS_LOOP}{source[end:]}"
