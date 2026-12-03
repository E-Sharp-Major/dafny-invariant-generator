import pytest

from application.durations import format_duration


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "0.0 s"), (4.24, "4.2 s"), (59.94, "59.9 s"), (60, "1 min 00 s"),
        (692, "11 min 32 s"), (3599, "59 min 59 s"), (3600, "1 h 00 min"), (3720, "1 h 02 min"),
        (7384, "2 h 03 min"),
    ],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected
