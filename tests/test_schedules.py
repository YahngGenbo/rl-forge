import pytest

from rl_lab.utils import linear_schedule


def test_linear_schedule_interpolates_and_clamps():
    schedule = linear_schedule(start=1.0, end=0.1, duration=9)
    values = [schedule(step) for step in (0, 3, 6, 9, 20)]
    assert values == pytest.approx([1.0, 0.7, 0.4, 0.1, 0.1])


def test_linear_schedule_supports_ascending_values():
    schedule = linear_schedule(start=0.0, end=1.0, duration=4)
    assert schedule(0) == pytest.approx(0.0)
    assert schedule(1) == pytest.approx(0.25)
    assert schedule(2) == pytest.approx(0.5)
    assert schedule(4) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("start", "end", "duration", "error"),
    [
        (float("nan"), 0.0, 10, ValueError),
        (0.0, float("inf"), 10, ValueError),
        (0.0, 1.0, 0, ValueError),
        (0.0, 1.0, -5, ValueError),
        (0.0, 1.0, 1.5, TypeError),
        (0.0, 1.0, True, TypeError),
    ],
)
def test_linear_schedule_rejects_invalid_arguments(start, end, duration, error):
    with pytest.raises(error):
        linear_schedule(start, end, duration)


def test_linear_schedule_rejects_negative_step():
    schedule = linear_schedule(1.0, 0.0, 10)
    with pytest.raises(ValueError):
        schedule(-1)
