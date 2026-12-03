import math
import numbers


def resolve_budget(budget: int | float, n: int) -> int:
    """Integers are counts; floats in (0, 1] are fractions; larger integral floats are counts."""
    if n <= 0 or not math.isfinite(budget) or budget <= 0:
        raise ValueError("pool size and selection budget must be positive and finite")
    if isinstance(budget, numbers.Integral):
        k = int(budget)
    elif budget <= 1:
        k = max(1, round(budget * n))
    elif float(budget).is_integer():
        k = int(budget)
    else:
        raise ValueError("absolute selection budget must be an integer")
    if k > n:
        raise ValueError(f"selection budget {k} exceeds candidate pool size {n}")
    return k
