import sys
from dataclasses import asdict
from pathlib import Path

from cli.args import parse_args
from domain import ConfigError, InfrastructureError
from infrastructure.bootstrap import build_pipeline
from infrastructure.config import Settings


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        settings = Settings.resolve(**asdict(args))
        source = _read(settings.input_path)
        pipeline = build_pipeline(
            settings,
            progress=_log,
            on_candidate=lambda candidate: _write(settings.output_path, candidate),
        )
        result = pipeline.run(source)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except InfrastructureError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3

    if result.ok:
        print(f"verified after {result.repair_rounds} repair rounds: {settings.output_path}")
        return 0
    print(
        f"not verified after {result.repair_rounds} repair rounds, "
        f"last attempt written to {settings.output_path}",
        file=sys.stderr,
    )
    for error in result.errors:
        print(f"\n{error}", file=sys.stderr)
    return 1


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as e:
        raise InfrastructureError(f"cannot read {path}: {e}") from e


def _write(path: Path, text: str) -> None:
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as e:
        raise InfrastructureError(f"cannot write {path}: {e}") from e


def _log(message: str) -> None:
    print(message, file=sys.stderr)
