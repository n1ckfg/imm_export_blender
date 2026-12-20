"""Port of libImmCore/src/libBasics/piTick.{h,cpp}.

Time is an exact integer number of ticks (``piTick``); there are
``kTicksPerSecond`` ticks in one second.  Only framerates that divide the
tick rate exactly are allowed.
"""

from __future__ import annotations

TICKS_PER_SECOND = 12600  # 2^3 * 3^2 * 5^2 * 7

# Allowed framerates: the divisors of TICKS_PER_SECOND in 1..511, ascending
# (mirrors piTick's iFrameRatesLUT built by iInitialize()).
_ALLOWED_FRAMERATES = tuple(
    i for i in range(1, 512) if (TICKS_PER_SECOND % i) == 0
)


def is_framerate_allowed(framerate: int) -> bool:
    """Mirrors ``piTick::IsFramerateAllowed`` (assert part omitted)."""
    framerate = int(framerate)
    if framerate <= 0:
        return False
    return (TICKS_PER_SECOND % framerate) == 0


def allowed_framerates() -> tuple[int, ...]:
    return _ALLOWED_FRAMERATES


def get_number_of_allowed_framerates(max_framerate: int) -> int:
    """Mirrors ``piTick::GetNumberOfAllowedFramerates``."""
    num = 0
    for f in _ALLOWED_FRAMERATES:
        if f > max_framerate:
            break
        num += 1
    return num


def index_to_framerate(index: int) -> int:
    return _ALLOWED_FRAMERATES[index]


def framerate_to_index(framerate: int) -> int:
    try:
        return _ALLOWED_FRAMERATES.index(int(framerate))
    except ValueError:
        raise ValueError(f"framerate {framerate} not allowed") from None


def from_frames(num_frames: int, framerate: int) -> int:
    """``piTick::FromFrames``: n * (TICKS_PER_SECOND // fps)."""
    framerate = int(framerate)
    if not is_framerate_allowed(framerate):
        raise ValueError(f"framerate {framerate} not allowed (must divide {TICKS_PER_SECOND})")
    return int(num_frames) * (TICKS_PER_SECOND // framerate)


def from_one_frame(framerate: int) -> int:
    framerate = int(framerate)
    if not is_framerate_allowed(framerate):
        raise ValueError(f"framerate {framerate} not allowed")
    return TICKS_PER_SECOND // framerate


def to_frames_floor(ticks: int, framerate: int) -> int:
    framerate = int(framerate)
    if not is_framerate_allowed(framerate):
        raise ValueError(f"framerate {framerate} not allowed")
    return (framerate * int(ticks)) // TICKS_PER_SECOND


def to_frames_ceil(ticks: int, framerate: int) -> int:
    framerate = int(framerate)
    if not is_framerate_allowed(framerate):
        raise ValueError(f"framerate {framerate} not allowed")
    num = framerate * int(ticks)
    return num // TICKS_PER_SECOND + (1 if (num % TICKS_PER_SECOND) > 0 else 0)


def to_frames_round(ticks: int, framerate: int) -> int:
    framerate = int(framerate)
    if not is_framerate_allowed(framerate):
        raise ValueError(f"framerate {framerate} not allowed")
    num = framerate * int(ticks)
    half = TICKS_PER_SECOND // 2
    return num // TICKS_PER_SECOND + (1 if (num % TICKS_PER_SECOND) > half else 0)


def to_seconds(ticks: int) -> float:
    return int(ticks) / float(TICKS_PER_SECOND)


def from_seconds(seconds: float) -> int:
    """``piTick::FromSeconds``: int64 cast of seconds*ticks (truncates toward zero)."""
    return int(int(seconds * float(TICKS_PER_SECOND)))


def to_micro_seconds(ticks: int) -> int:
    return int(1000000.0 * (int(ticks) / float(TICKS_PER_SECOND)))


def from_micro_seconds(microseconds: int) -> int:
    return int(int(microseconds) * float(TICKS_PER_SECOND) / 1000000.0)


def double(ticks: int) -> float:  # piTick::CastDouble
    return float(int(ticks))


def cast_int(ticks: int) -> int:  # piTick::CastInt
    return int(ticks)
