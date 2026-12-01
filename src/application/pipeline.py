import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from application.dafny_source import apply_invariants, find_annotated_loops
from application.generator import InvariantGenerator
from application.ports import Verifier
from domain import ConfigError, DafnySyntaxError, VerificationResult

_ERROR_LINE = re.compile(r"[^\s(]+\((\d+),\d+\)")


@dataclass(frozen=True, slots=True)
class PipelineResult:
    ok: bool
    source: str
    invariants: tuple[tuple[str, ...], ...]
    errors: tuple[str, ...]
    repair_rounds: int


class Pipeline:
    def __init__(
        self,
        generator: InvariantGenerator,
        verifier: Verifier,
        max_repair_iterations: int,
        progress: Callable[[str], None] = lambda message: None,
        on_candidate: Callable[[str], None] = lambda source: None,
    ) -> None:
        self._generator = generator
        self._verifier = verifier
        self._max_repair_iterations = max_repair_iterations
        self._progress = progress
        self._on_candidate = on_candidate

    def run(self, source: str) -> PipelineResult:
        loops = find_annotated_loops(source)
        if not loops:
            raise ConfigError(
                "no `// @AI : Generate Invariant` annotation found; "
                "put it on its own line right before a loop"
            )

        self._progress("checking the program parses and type-checks")
        syntax = self._verifier.check_syntax(source)
        if not syntax.ok:
            raise DafnySyntaxError(syntax.errors)

        bare = apply_invariants(source, [[] for _ in loops])
        self._progress("verifying the program without invariants")
        baseline = self._verifier.verify(bare)
        if baseline.ok:
            self._progress("the program already verifies without invariants")
            self._on_candidate(bare)
            return PipelineResult(
                ok=True,
                source=bare,
                invariants=tuple(() for _ in loops),
                errors=(),
                repair_rounds=0,
            )

        invariants = [list(loop.invariants) for loop in loops]
        current = source
        for index in range(len(loops)):
            self._progress(f"generating invariants for loop {index + 1}/{len(loops)}")
            invariants[index] = self._generator.generate(current, index, baseline.errors)
            current = apply_invariants(source, invariants)

        result = self._check(current)
        rounds = 0
        while not result.ok and rounds < self._max_repair_iterations:
            rounds += 1
            targets = _faulty_loops(current, result.errors)
            self._progress(
                f"repair round {rounds}/{self._max_repair_iterations} "
                f"(loops {', '.join(str(i + 1) for i in targets)})"
            )
            previous = current
            for index in targets:
                repaired = self._generator.repair(current, index, result.errors)
                if repaired:
                    invariants[index] = repaired
                    current = apply_invariants(source, invariants)
            if current == previous:
                self._progress("the model changed nothing, skipping verification")
            else:
                result = self._check(current)

        return PipelineResult(
            ok=result.ok,
            source=current,
            invariants=tuple(tuple(clauses) for clauses in invariants),
            errors=tuple(result.errors),
            repair_rounds=rounds,
        )

    def _check(self, candidate: str) -> VerificationResult:
        self._on_candidate(candidate)
        self._progress("verifying")
        return self._verifier.verify(candidate)


def _faulty_loops(source: str, errors: Sequence[str]) -> list[int]:
    """Indexes of the loops whose text span contains an error; every loop if none can be told"""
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
