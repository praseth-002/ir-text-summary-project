"""Retrieval metrics. qrels: {query: set(relevant doc_ids)}; run: ranked list of doc_ids."""


def precision_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / k


def recall_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked, relevant):
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1 / i
    return 0.0


def evaluate(search_fn, qrels, k=5):
    """search_fn(query) -> ranked doc_ids.  Returns macro-averaged P@k, R@k, MRR."""
    P = R = M = 0.0
    for q, rel in qrels.items():
        ranked = search_fn(q)
        P += precision_at_k(ranked, rel, k)
        R += recall_at_k(ranked, rel, k)
        M += reciprocal_rank(ranked, rel)
    n = len(qrels) or 1
    return {f"P@{k}": P / n, f"R@{k}": R / n, "MRR": M / n}


def set_metrics(retrieved, relevant):
    """Precision / recall / F1 of an unordered result set (used for Boolean retrieval)."""
    retrieved = set(retrieved)
    hit = len(retrieved & relevant)
    p = hit / len(retrieved) if retrieved else 0.0
    r = hit / len(relevant) if relevant else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate_set(search_fn, qrels):
    """search_fn(query) -> unordered doc_ids.  Macro-averaged set P, R, F1 and mean result size."""
    P = R = F = size = 0.0
    for q, rel in qrels.items():
        got = search_fn(q)
        p, r, f = set_metrics(got, rel)
        P, R, F, size = P + p, R + r, F + f, size + len(got)
    n = len(qrels) or 1
    return {"P": P / n, "R": R / n, "F1": F / n, "|ret|": size / n}
