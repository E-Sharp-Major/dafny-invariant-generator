import logging
import sys
import time

LOGGER_NAME = "dafny_invariant"
_HANDLER_FLAG = "_dafny_invariant_handler"


class ElapsedFormatter(logging.Formatter):
    """Prefixes each line with the time since logging was configured, like [03:25]"""

    def __init__(self, started: float) -> None:
        super().__init__()
        self._started = started

    def format(self, record: logging.LogRecord) -> str:
        elapsed = max(0, int(record.created - self._started))
        minutes, seconds = divmod(elapsed, 60)
        hours, minutes = divmod(minutes, 60)
        prefix = f"[{hours}:{minutes:02d}:{seconds:02d}]" if hours else f"[{minutes:02d}:{seconds:02d}]"
        text = f"{prefix} {record.getMessage()}"
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        return text


def configure_logging(verbose: bool = False) -> logging.Logger:
    """Send the application's log to stderr; safe to call again, the old handler is replaced"""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_FLAG, False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    setattr(handler, _HANDLER_FLAG, True)
    handler.setFormatter(ElapsedFormatter(time.time()))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    return logger
