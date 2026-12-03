import logging
import sys

import pytest

from infrastructure.logging_setup import LOGGER_NAME, ElapsedFormatter, configure_logging


@pytest.fixture(autouse=True)
def clean_logger():
    logger = logging.getLogger(LOGGER_NAME)
    before = (list(logger.handlers), logger.level)
    yield logger
    logger.handlers[:] = before[0]
    logger.setLevel(before[1])


def record(created, message="hello"):
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, message, None, None)
    rec.created = created
    return rec


@pytest.mark.parametrize(
    ("elapsed", "prefix"),
    [(0, "[00:00]"), (5.9, "[00:05]"), (65, "[01:05]"), (3599, "[59:59]"), (3725, "[1:02:05]")],
)
def test_prefix_is_the_elapsed_time(elapsed, prefix):
    assert ElapsedFormatter(100.0).format(record(100.0 + elapsed)) == f"{prefix} hello"


def test_clock_going_backwards_is_clamped_to_zero():
    assert ElapsedFormatter(100.0).format(record(90.0)).startswith("[00:00]")


def test_exception_text_is_appended():
    try:
        raise ValueError("boom")
    except ValueError:
        rec = record(0.0)
        rec.exc_info = sys.exc_info()
    assert "ValueError: boom" in ElapsedFormatter(0.0).format(rec)


def test_info_goes_to_stderr_and_debug_is_hidden(capsys):
    configure_logging()
    child = logging.getLogger(f"{LOGGER_NAME}.pipeline")
    child.info("visible")
    child.debug("hidden")
    err = capsys.readouterr().err
    assert "visible" in err and "hidden" not in err


def test_verbose_shows_debug(capsys):
    configure_logging(verbose=True)
    logging.getLogger(f"{LOGGER_NAME}.pipeline").debug("detail")
    assert "detail" in capsys.readouterr().err


def test_configuring_twice_does_not_duplicate_lines(capsys):
    configure_logging()
    configure_logging()
    logging.getLogger(f"{LOGGER_NAME}.pipeline").info("once")
    assert capsys.readouterr().err.count("once") == 1


def test_foreign_handlers_are_kept(clean_logger):
    other = logging.NullHandler()
    clean_logger.addHandler(other)
    configure_logging()
    assert other in clean_logger.handlers


def test_follows_the_current_stderr(capsys):
    configure_logging()
    logging.getLogger(f"{LOGGER_NAME}.x").info("to capsys")
    assert "to capsys" in capsys.readouterr().err
