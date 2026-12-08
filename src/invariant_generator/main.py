import sys
from dataclasses import asdict
from pathlib import Path

from application.durations import format_duration
from application.pipeline import describe_tokens
from application.report import ReportInfo, render_report, summary
from cli.args import parse_args
from domain import ConfigError, InfrastructureError
from infrastructure.bootstrap import build_pipeline
from infrastructure.config import Settings
from infrastructure.logging_setup import configure_logging


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        settings = Settings.resolve(**asdict(args))
        configure_logging(settings.verbose)
        source = _read(settings.input_path)
        pipeline = build_pipeline(
            settings,
            on_candidate=lambda candidate: _write(settings.output_path, candidate),
        )
        result = pipeline.run(source)
        if result.source is not None:
            _write(settings.output_path, result.source)
        if settings.report_path is not None:
            info = ReportInfo(
                input_name=settings.input_path.name,
                model=settings.model.id,
                provider=settings.provider,
                temperature=settings.model.temperature,
                max_repair_iterations=settings.max_repair_iterations,
            )
            _write(settings.report_path, render_report(result, info))
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except InfrastructureError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3

    if result.ok:
        print(
            f"verified after {result.repair_rounds} repair rounds in "
            f"{format_duration(result.total_seconds)}: {settings.output_path}"
        )
        if result.usage.total_tokens:
            print(f"tokens: {describe_tokens(result.usage)}")
        return 0

    written = (
        f"best attempt written to {settings.output_path}"
        if result.source is not None
        else "no program was produced"
    )
    print(
        f"not verified after {result.repair_rounds} repair rounds and "
        f"{format_duration(result.total_seconds)}, {written}",
        file=sys.stderr,
    )
    for line in summary(result):
        print(line, file=sys.stderr)
    if result.usage.total_tokens:
        print(f"tokens: {describe_tokens(result.usage)}", file=sys.stderr)
    for error in result.errors:
        print(f"\n{error}", file=sys.stderr)
    if result.note:
        print(f"\nstopped: {result.note}", file=sys.stderr)
    if result.llm_error:
        print(f"\nerror: {result.llm_error}", file=sys.stderr)
        return 3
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

