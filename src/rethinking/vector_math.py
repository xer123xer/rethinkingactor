from __future__ import annotations

import math



def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)



def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    variance = sum((value - mu) ** 2 for value in values) / len(values)
    return math.sqrt(variance)



def l2_norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))



def add(a: list[float], b: list[float]) -> list[float]:
    return [left + right for left, right in zip(a, b)]



def sub(a: list[float], b: list[float]) -> list[float]:
    return [left - right for left, right in zip(a, b)]



def scale(vector: list[float], factor: float) -> list[float]:
    return [value * factor for value in vector]
  


def mean_vector(rows: list[list[float]]) -> list[float]:
    if not rows:
        return []
    width = len(rows[0])
    return [mean([row[index] for row in rows]) for index in range(width)]



def standardize_rows(rows: list[list[float]]) -> list[list[float]]:
    if not rows:
        return []
    width = len(rows[0])
    columns = [[row[index] for row in rows] for index in range(width)]
    mus = [mean(column) for column in columns]
    sigmas = [std(column) for column in columns]
    standardized: list[list[float]] = []
    for row in rows:
        new_row: list[float] = []
        for index, value in enumerate(row):
            sigma = sigmas[index]
            if sigma == 0.0:
                new_row.append(0.0)
            else:
                new_row.append((value - mus[index]) / sigma)
        standardized.append(new_row)
    return standardized


def normalize_rows(rows: list[list[float]]) -> list[list[float]]:
    """Normalize each row to unit L2 norm. Zero vectors are left as-is."""
    result: list[list[float]] = []
    for row in rows:
        norm = l2_norm(row)
        if norm == 0.0:
            result.append(list(row))
        else:
            result.append([value / norm for value in row])
    return result



def topk_abs(vector: list[float], k: int) -> tuple[list[int], list[float]]:
    ranked = sorted(
        enumerate(vector),
        key=lambda item: (abs(item[1]), -item[0]),
        reverse=True,
    )
    chosen = ranked[: max(0, min(k, len(vector)))]
    indices = [index for index, _ in chosen]
    values = [value for _, value in chosen]
    return indices, values


def topk_positive(vector: list[float], k: int) -> tuple[list[int], list[float]]:
    ranked = sorted(
        ((index, value) for index, value in enumerate(vector) if value > 0.0),
        key=lambda item: (item[1], -item[0]),
        reverse=True,
    )
    chosen = ranked[: max(0, min(k, len(ranked)))]
    indices = [index for index, _ in chosen]
    values = [value for _, value in chosen]
    return indices, values


def sparse_vector(length: int, indices: list[int], values: list[float]) -> list[float]:
    vector = [0.0 for _ in range(length)]
    for index, value in zip(indices, values):
        vector[index] = value
    return vector
