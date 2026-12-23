import numpy as np


def budget_count(size, percent):
    return (int(size) * int(percent) + 99) // 100


def weights(groups, n):
    """Largest remainders. Caller supplies groups in ascending lithology order."""
    sizes = [len(j) for j in groups]
    total = sum(sizes)
    if not total or not 0 <= n <= total:
        raise ValueError("Invalid batch or quota")
    parts = [divmod(s * int(n), total) for s in sizes]
    take = [q for q, _ in parts]
    for i in sorted(range(len(parts)), key=lambda i: (-parts[i][1], i))[:n-sum(take)]:
        take[i] += 1
    assert sum(take) == n and all(q <= s for q, s in zip(take, sizes))
    return np.array(take)


def ranking(p, ties):
    z = np.empty(len(p), int)
    z[np.lexsort((ties, -p))] = np.arange(1, len(p) + 1)
    return z