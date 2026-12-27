from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from typing_extensions import TypeIs

T = TypeVar('T')

# helpers

def exists(v: T | None) -> TypeIs[T]:
    return v is not None

def default(v: T | None, d: T) -> T:
    return v if exists(v) else d

def first(it: Iterable[T], fallback: T | None = None) -> T | None:
    return next(iter(it), fallback)

def pair(t: int | tuple[int, int]) -> tuple[int, int]:
    return t if isinstance(t, tuple) else (t, t)

def divisible_by(num: int, den: int) -> bool:
    return (num % den) == 0

def parse_bool_flag(raw: str) -> bool | None:
    val = raw.strip().lower()
    if val in {'1', 'true', 'yes', 'on'}:
        return True
    if val in {'0', 'false', 'no', 'off'}:
        return False
    return None
