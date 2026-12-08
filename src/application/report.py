import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from application.durations import format_duration
from application.pipeline import Attempt, PipelineResult, describe_tokens

_CATEGORIES = (
    (r"could not be proved on entry|might not hold on entry", "invariant not established on entry"),
    (r"could not be (?:proved to be )?maintained|might not be maintained", "invariant not maintained by the loop"),
    (r"postcondition (could not|might not)", "postcondition not proved"),
    (r"assertion (could not|might not)", "assertion not proved"),
    (r"definite-assignment|might be uninitialized", "uses a variable that is not assigned yet"),
    (r"out of range", "index out of range"),
    (r"timed out", "verification timed out"),
    (
        r"unresolved|invalid |expected|mismatch|incompatible|not declared|cannot|"
        r"parse error|type of|not a",
        "syntax or type error",
    ),
)


@dataclass(frozen=True, slots=True)
class ReportInfo:
    input_name: str
    model: str
    provider: str
    temperature: float
    max_repair_iterations: int


def categorize(error: str) -> str:
    first = error.splitlines()[0] if error.strip() else ""
    for pattern, name in _CATEGORIES:
        if re.search(pattern, first, re.IGNORECASE):
            return name
    return "other"


def count_categories(errors: Sequence[str]) -> list[tuple[str, int]]:
    return Counter(categorize(error) for error in errors).most_common()


def summary(result: PipelineResult) -> list[str]:
    best = _best_attempt(result)
    if best is None:
        return ["no candidate program was produced"]
    lines = [
        f"best attempt: #{best.number} ({best.stage}), {len(best.errors)} error(s), "
        f"{len(result.attempts)} attempt(s) in total"
    ]
    lines += [f"  {count}x {name}" for name, count in count_categories(best.errors)]
    return lines


def render_report(result: PipelineResult, info: ReportInfo) -> str:
    title = f"Invariant generation report: {info.input_name}"
    out: list[str] = [title, "=" * len(title), ""]
    facts = [
        ("Outcome", _outcome(result)),
        ("Model", f"{info.model} ({info.provider}), temperature {info.temperature:g}"),
        ("Repair rounds", f"{result.repair_rounds} of {info.max_repair_iterations} allowed"),
        (
            "Time",
            f"{format_duration(result.total_seconds)} in total, model "
            f"{format_duration(result.model_seconds)}, Dafny {format_duration(result.dafny_seconds)}",
        ),
        ("Tokens", describe_tokens(result.usage)),
        (
            "Verifier runs",
            f"{sum(1 for a in result.attempts if not a.repeated)} "
            f"({sum(1 for a in result.attempts if a.repeated)} repeated programs reused)",
        ),
    ]
    out += _pairs(facts)

    out += _section("Annotations")
    rows: list[tuple[str, str]] = []
    for number, loop_rules in enumerate(result.rules, 1):
        for position, rule in enumerate(loop_rules or ("no extra rules",)):
            rows.append((f"Loop {number}" if position == 0 else "", rule))
    out += _pairs(rows)

    out += _section("Dafny on the program without invariants")
    out += _error_list(result.baseline_errors)

    out += _section("Attempts")
    out += _table(
        [
            "no", "stage", "temp", "errors", "main problem", "rejected",
            "prompt", "answer", "thinking", "model", "Dafny",
        ],
        [_attempt_row(attempt) for attempt in result.attempts],
        "><>><>>>>>>",
    )

    if not result.ok:
        out += _section("Why it did not verify")
        out += [f"{i}. {reason}" for i, reason in enumerate(_reasons(result), 1)]

    best = _best_attempt(result)
    if best is not None:
        out += _section("Verified invariants" if result.ok else f"Best attempt (#{best.number})")
        for number, clauses in enumerate(best.invariants, 1):
            out += [f"Loop {number}:", *_indent(clauses), ""]
        if best.errors:
            out += ["Remaining Dafny errors:", ""] + _error_list(best.errors)
        if best.rejected:
            out += ["", "Rejected by the author's rules before verification:", ""]
            out += _indent(best.rejected)
    return "\n".join(out).rstrip() + "\n"


def _section(title: str) -> list[str]:
    return ["", title, "=" * len(title), ""]


def _pairs(pairs: Sequence[tuple[str, str]]) -> list[str]:
    width = max((len(key) for key, _ in pairs), default=0)
    return [f"{key:<{width}}  {value}".rstrip() for key, value in pairs]


def _indent(lines: Sequence[str]) -> list[str]:
    return [f"    {line}" if line else "" for text in lines for line in text.splitlines() or [""]]


def _attempt_row(attempt: Attempt) -> list[str]:
    problems = count_categories(attempt.errors)
    return [
        str(attempt.number),
        attempt.stage + (" (repeated)" if attempt.repeated else ""),
        f"{attempt.temperature:g}",
        str(len(attempt.errors)),
        problems[0][0] if problems else "none",
        str(len(attempt.rejected)),
        str(attempt.usage.prompt_tokens),
        str(attempt.usage.answer_tokens),
        "?" if attempt.usage.reasoning_tokens is None else str(attempt.usage.reasoning_tokens),
        format_duration(attempt.model_seconds),
        format_duration(attempt.dafny_seconds),
    ]


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], aligns: str) -> list[str]:
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows)]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(f"{cell:{align}{width}}" for cell, align, width in zip(cells, aligns, widths)).rstrip()

    return [line(header), *(line(row) for row in rows)]


def _outcome(result: PipelineResult) -> str:
    if result.ok:
        return "verified" if result.attempts else "the program already verifies without invariants"
    if result.llm_error:
        return f"stopped, the model request failed: {result.llm_error}"
    return "not verified"


def _reasons(result: PipelineResult) -> list[str]:
    reasons: list[str] = []
    attempts = result.attempts
    if result.llm_error:
        reasons.append(f"The model request failed and the run stopped early: {result.llm_error}")
    if not attempts:
        reasons.append("The model produced no program that could be verified.")
        return reasons
    best = _best_attempt(result)
    reasons.append(
        f"No attempt verified. The closest one (#{best.number}) still has {len(best.errors)} error(s)."
    )
    everything = [error for attempt in attempts if not attempt.repeated for error in attempt.errors]
    for name, count in count_categories(everything)[:3]:
        reasons.append(f"{count} Dafny error(s) over all attempts: {name}.")
    repeated = sum(1 for attempt in attempts if attempt.repeated)
    if repeated:
        reasons.append(
            f"The model returned an already-tried invariant list in {repeated} round(s), "
            "so those rounds added no new information."
        )
    rejected = sum(len(attempt.rejected) for attempt in attempts)
    if rejected:
        reasons.append(
            f"{rejected} generated invariant(s) broke the author's rules and were dropped before verification."
        )
    if result.truncated_replies:
        reasons.append(
            f"{result.truncated_replies} model reply(ies) hit the token limit and may have been "
            "cut off, raise --max-tokens."
        )
    if result.note:
        reasons.append(result.note[0].upper() + result.note[1:] + ".")
    if len(attempts) - 1 >= result.repair_rounds and result.repair_rounds:
        reasons.append("The repair rounds ran out before an invariant list verified.")
    return reasons


def _error_list(errors: Sequence[str]) -> list[str]:
    if not errors:
        return ["No errors."]
    lines: list[str] = []
    for position, error in enumerate(errors):
        if position:
            lines.append("")
        lines += _indent([error])
    return lines


def _best_attempt(result: PipelineResult) -> Attempt | None:
    return next((a for a in result.attempts if a.source == result.source), None) if result.source else None
