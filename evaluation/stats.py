"""Small statistics helpers for comparing two systems on the same queries (standard library only).

paired_randomization_test   two-sided p-value for "system A and B have the same mean score".
                            Under the null hypothesis the label A/B of each query's pair of scores
                            is arbitrary, so we flip the sign of each per-query difference at random
                            and count how often the mean difference is at least as large as the one
                            observed (Smucker, Allan & Carterette, 2007, recommend this test for IR).
wins_ties_losses            per-query counts, easier to read than a p-value with only ~22 queries.
pearson / spearman          correlation, used for "does retrieval precision predict summary quality".
"""
import math
import random


def paired_randomization_test(a, b, trials=10000, seed=0):
    """Two-sided p-value. a, b: per-query scores in the same query order."""
    if len(a) != len(b):
        raise ValueError("a and b must have one score per query, in the same order")
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n == 0:
        return 1.0
    observed = abs(sum(d)) / n
    if observed < 1e-12:
        return 1.0
    rnd = random.Random(seed)
    hits = 0
    for _ in range(trials):
        s = sum(x if rnd.random() < 0.5 else -x for x in d)
        if abs(s) / n >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (trials + 1)          # add-one so p is never exactly 0


def wins_ties_losses(a, b, eps=1e-9):
    w = t = l = 0
    for x, y in zip(a, b):
        if abs(x - y) < eps:
            t += 1
        elif x > y:
            w += 1
        else:
            l += 1
    return {"wins": w, "ties": t, "losses": l}


def pearson(x, y):
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def ranks(xs):
    """1-based ranks, ties get the average of the ranks they span."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))
