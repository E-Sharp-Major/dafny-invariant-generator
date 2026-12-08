import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from application.dafny_source import apply_invariants, find_annotated_loops
from application.durations import format_duration
from application.generator import Generation, InvariantGenerator
from application.ports import Verifier
from application.prompts import rules_of
from application.rules import split_forbidden
from domain import ConfigError, DafnySyntaxError, LLMUnavailableError, Usage, VerificationResult

MAX_REPEAT_RETRIES = 2
MAX_STUCK_ROUNDS = 3
TEMPERATURE_STEP = 0.3
MAX_TEMPERATURE = 1.0
TRIED_SHOWN = 3

logger = logging.getLogger("dafny_invariant.pipeline")

_ERROR_LINE = re.compile(r"[^\s(]+\((\d+),\d+\)")


@dataclass(frozen=True, slots=True)
class Attempt:
    number: int
    stage: str
    temperature: float
    invariants: tuple[tuple[str, ...], ...]
    rejected: tuple[str, ...]
    errors: tuple[str, ...]
    ok: bool
    source: str
    repeated: bool = False
    model_seconds: float = 0.0
    dafny_seconds: float = 0.0
    usage: Usage = Usage()


@dataclass(frozen=True, slots=True)
class PipelineResult:
    ok: bool
    source: str | None
    invariants: tuple[tuple[str, ...], ...]
    errors: tuple[str, ...]
    repair_rounds: int
    attempts: tuple[Attempt, ...] = ()
    baseline_errors: tuple[str, ...] = ()
    rules: tuple[tuple[str, ...], ...] = ()
    llm_error: str | None = None
    note: str | None = None
    total_seconds: float = 0.0
    model_seconds: float = 0.0
    dafny_seconds: float = 0.0
    usage: Usage = Usage()
    truncated_replies: int = 0


@dataclass
class _State:
    source: str
    forbidden: list[tuple[str, ...]]
    invariants: list[list[str]]
    current: str = ""
    tried: list[list[tuple[str, ...]]] = field(default_factory=list)
    last_rejected: list[list[str]] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    cache: dict[str, VerificationResult] = field(default_factory=dict)
    rejected: list[str] = field(default_factory=list)
    llm_error: str | None = None
    note: str | None = None
    stuck: int = 0
    started: float = 0.0
    model_seconds: float = 0.0
    dafny_seconds: float = 0.0
    model_since_attempt: float = 0.0
    usage: Usage = Usage()
    usage_since_attempt: Usage = Usage()
    truncated: int = 0


class Pipeline:
    def __init__(
        self,
        generator: InvariantGenerator,
        verifier: Verifier,
        max_repair_iterations: int,
        on_candidate: Callable[[str], None] = lambda source: None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._generator = generator
        self._verifier = verifier
        self._max_repair_iterations = max_repair_iterations
        self._on_candidate = on_candidate
        self._clock = clock

    def run(self, source: str) -> PipelineResult:
        loops = find_annotated_loops(source)
        if not loops:
            raise ConfigError(
                "no `// @AI : Generate Invariant` annotation found; "
                "put it on its own line right before a loop"
            )

        state = _State(
            source=source,
            forbidden=[loop.forbidden for loop in loops],
            invariants=[list(loop.invariants) for loop in loops],
            current=source,
            tried=[[] for _ in loops],
            last_rejected=[[] for _ in loops],
            started=self._clock(),
        )
        rules = tuple(tuple(rules_of(source, i)) for i in range(len(loops)))
        for number, loop in enumerate(loops, 1):
            for name, hint in loop.inferred:
                logger.info("loop %d: understood '%s' as: forbid %s", number, hint, name)
            for rule in rules[number - 1]:
                logger.info("loop %d: rule: %s", number, rule)

        logger.info("checking that the program parses and type-checks")
        syntax, seconds = self._timed(state, "dafny", self._verifier.check_syntax, source)
        if not syntax.ok:
            raise DafnySyntaxError(syntax.errors)
        logger.info("syntax check passed in %s", format_duration(seconds))

        bare = apply_invariants(source, [[] for _ in loops])
        logger.info("verifying the program without invariants")
        baseline, seconds = self._timed(state, "dafny", self._verifier.verify, bare)
        if baseline.ok:
            logger.info("the program already verifies without invariants (%s)", format_duration(seconds))
            self._on_candidate(bare)
            return PipelineResult(
                ok=True,
                source=bare,
                invariants=tuple(() for _ in loops),
                errors=(),
                repair_rounds=0,
                rules=rules,
                total_seconds=self._clock() - state.started,
                model_seconds=state.model_seconds,
                dafny_seconds=state.dafny_seconds,
            )
        logger.info(
            "without invariants Dafny reports %d error(s) in %s", len(baseline.errors),
            format_duration(seconds),
        )

        self._generate_all(state, baseline.errors)
        rounds = 0
        if state.llm_error is None:
            result = self._verify(state, "generation", self._generator.params.temperature)
            while (
                not result.ok
                and rounds < self._max_repair_iterations
                and state.llm_error is None
                and state.note is None
            ):
                rounds += 1
                result = self._repair_round(state, rounds, result)

        finished = _finish(state, rounds, baseline.errors, rules, self._clock() - state.started)
        logger.info(
            "finished in %s (model %s, Dafny %s)",
            format_duration(finished.total_seconds),
            format_duration(finished.model_seconds),
            format_duration(finished.dafny_seconds),
        )
        if finished.usage.total_tokens:
            logger.info("tokens in total: %s", describe_usage(Generation([], finished.usage)))
        return finished

    def _generate_all(self, state: _State, baseline_errors: Sequence[str]) -> None:
        total = len(state.invariants)
        for index in range(total):
            logger.info("generating invariants for loop %d/%d", index + 1, total)
            try:
                generation, seconds = self._timed(
                    state, "model", self._generator.generate, state.current, index, baseline_errors
                )
            except LLMUnavailableError as exc:
                state.llm_error = str(exc)
                logger.error("the model request failed: %s", exc)
                return
            clauses = self._received(state, generation)
            logger.info(
                "loop %d/%d: the model wrote %d invariant(s) in %s",
                index + 1, total, len(clauses), format_duration(seconds),
            )
            logger.info("loop %d/%d: tokens: %s", index + 1, total, describe_usage(generation, seconds))
            logger.debug("invariants for loop %d: %s", index + 1, clauses)
            kept, rejected = split_forbidden(clauses, state.forbidden[index])
            self._note_rejected(state, rejected)
            state.last_rejected[index] = rejected
            state.invariants[index] = kept
            state.tried[index].append(tuple(kept))
            state.current = apply_invariants(state.source, state.invariants)

    def _repair_round(
        self, state: _State, number: int, result: VerificationResult
    ) -> VerificationResult:
        targets = _faulty_loops(state.current, result.errors)
        logger.info(
            "repair round %d/%d (loops %s)",
            number, self._max_repair_iterations, ", ".join(str(i + 1) for i in targets),
        )
        temperature = self._generator.params.temperature
        try:
            for index in targets:
                temperature = max(temperature, self._repair_loop(state, index, result.errors))
        except LLMUnavailableError as exc:
            state.llm_error = str(exc)
            logger.error("the model request failed: %s", exc)
            return result
        return self._verify(state, f"repair {number}", temperature)

    def _repair_loop(self, state: _State, index: int, errors: Sequence[str]) -> float:
        base = self._generator.params.temperature
        temperature = base
        for retry in range(MAX_REPEAT_RETRIES + 1):
            if retry:
                temperature = min(MAX_TEMPERATURE, base + TEMPERATURE_STEP * retry)
                logger.info(
                    "loop %d: the model repeated itself, retrying at temperature %g",
                    index + 1, temperature,
                )
            current = tuple(state.invariants[index])
            shown = [list(t) for t in state.tried[index] if t != current][-TRIED_SHOWN:]
            generation, seconds = self._timed(
                state, "model", self._generator.repair,
                state.current, index, errors, shown, temperature if retry else None,
                list(state.last_rejected[index]),
            )
            clauses = self._received(state, generation)
            logger.info(
                "loop %d: the model wrote %d invariant(s) in %s",
                index + 1, len(clauses), format_duration(seconds),
            )
            logger.info("loop %d: tokens: %s", index + 1, describe_usage(generation, seconds))
            logger.debug("invariants for loop %d: %s", index + 1, clauses)
            kept, rejected = split_forbidden(clauses, state.forbidden[index])
            self._note_rejected(state, rejected)
            state.last_rejected[index] = rejected
            if kept and tuple(kept) not in state.tried[index]:
                state.invariants[index] = kept
                state.tried[index].append(tuple(kept))
                state.current = apply_invariants(state.source, state.invariants)
                return temperature
        return temperature

    def _verify(self, state: _State, stage: str, temperature: float) -> VerificationResult:
        cached = state.cache.get(state.current)
        seconds = 0.0
        if cached is not None:
            logger.info("this exact program was already verified, reusing the result")
            state.stuck += 1
            if state.stuck >= MAX_STUCK_ROUNDS:
                state.note = f"the model returned already-tried invariants {state.stuck} times in a row"
            result = cached
        else:
            state.stuck = 0
            self._on_candidate(state.current)
            logger.info("verifying")
            result, seconds = self._timed(state, "dafny", self._verifier.verify, state.current)
            state.cache[state.current] = result
            logger.info(
                "Dafny finished in %s: %s", format_duration(seconds),
                "verified" if result.ok else f"{len(result.errors)} error(s)",
            )
        state.attempts.append(
            Attempt(
                number=len(state.attempts) + 1,
                stage=stage,
                temperature=temperature,
                invariants=tuple(tuple(clauses) for clauses in state.invariants),
                rejected=tuple(state.rejected),
                errors=tuple(result.errors),
                ok=result.ok,
                source=state.current,
                repeated=cached is not None,
                model_seconds=state.model_since_attempt,
                dafny_seconds=seconds,
                usage=state.usage_since_attempt,
            )
        )
        state.model_since_attempt = 0.0
        state.usage_since_attempt = Usage()
        state.rejected.clear()
        return result

    def _timed(self, state: _State, bucket: str, call, *args):
        start = self._clock()
        try:
            value = call(*args)
        except BaseException:
            self._spent(state, bucket, self._clock() - start)
            raise
        elapsed = self._clock() - start
        self._spent(state, bucket, elapsed)
        return value, elapsed

    @staticmethod
    def _spent(state: _State, bucket: str, elapsed: float) -> None:
        if bucket == "model":
            state.model_seconds += elapsed
            state.model_since_attempt += elapsed
        else:
            state.dafny_seconds += elapsed

    @staticmethod
    def _received(state: _State, generation: Generation) -> list[str]:
        state.usage += generation.usage
        state.usage_since_attempt += generation.usage
        if generation.finish_reason == "length":
            state.truncated += 1
            logger.warning(
                "the reply hit the token limit, the model may have been cut off (raise --max-tokens)"
            )
        return generation.invariants

    def _note_rejected(self, state: _State, rejected: Sequence[str]) -> None:
        if rejected:
            logger.info("rules rejected %d invariant(s)", len(rejected))
            for item in rejected:
                logger.debug("rejected: %s", item)
            state.rejected += rejected


def _finish(
    state: _State,
    rounds: int,
    baseline_errors: Sequence[str],
    rules: tuple[tuple[str, ...], ...],
    total_seconds: float,
) -> PipelineResult:
    best = _best(state.attempts)
    return PipelineResult(
        ok=best is not None and best.ok,
        source=best.source if best else None,
        invariants=best.invariants if best else tuple(tuple(c) for c in state.invariants),
        errors=best.errors if best else (),
        repair_rounds=rounds,
        attempts=tuple(state.attempts),
        baseline_errors=tuple(baseline_errors),
        rules=rules,
        llm_error=state.llm_error,
        note=state.note,
        total_seconds=total_seconds,
        model_seconds=state.model_seconds,
        dafny_seconds=state.dafny_seconds,
        usage=state.usage,
        truncated_replies=state.truncated,
    )


def describe_tokens(usage: Usage) -> str:
    parts = [f"prompt {usage.prompt_tokens}", f"answer {usage.answer_tokens}"]
    if usage.reasoning_tokens is not None:
        parts.append(f"thinking {usage.reasoning_tokens}" + (" (estimated)" if usage.estimated else ""))
    parts.append(f"total {usage.total_tokens}")
    return ", ".join(parts)


def describe_usage(generation: Generation, seconds: float = 0.0) -> str:
    usage = generation.usage
    parts = [describe_tokens(usage)]
    if seconds > 0 and usage.completion_tokens:
        parts.append(f"{usage.completion_tokens / seconds:.1f} generated tok/s")
    if generation.finish_reason == "length":
        parts.append("stopped by the token limit")
    return ", ".join(parts)


def _best(attempts: Sequence[Attempt]) -> Attempt | None:
    if not attempts:
        return None
    verified = [a for a in attempts if a.ok]
    if verified:
        return verified[-1]
    return min(attempts, key=lambda a: (len(a.errors), -a.number))


def _faulty_loops(source: str, errors: Sequence[str]) -> list[int]:
    """Indexes of the loops whose text span contains an error, or every loop if none can be told"""
    loops = find_annotated_loops(source)
    starts = [loop.line for loop in loops]
    found: set[int] = set()
    for error in errors:
        match = _ERROR_LINE.match(error)
        if match is None:
            continue
        line = int(match.group(1))
        owners = [i for i, start in enumerate(starts) if start <= line]
        if owners:
            found.add(owners[-1])
    return sorted(found) if found else list(range(len(loops)))
