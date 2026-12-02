"""Where a row's own entry stands among its group's. A score matrix s (n x group) holds, in row i, row i's
score against each member of its group of `group` consecutive rows; its own is at column i % group.
"""

import numpy as np


def own(s):
    """For each row, the rank of its own entry among the row: 1 is the highest."""
    n, group = s.shape
    mine = s[np.arange(n), np.arange(n) % group]
    return (s > mine[:, None]).sum(1) + 1


def own_by_column(s):
    """For each row, the rank of its own entry within its column of its group's block: among the
    group's rows scored against the same member, where its own row stands."""
    n, group = s.shape
    blocks = s.reshape(n // group, group, group)
    return np.concatenate([(b > np.diag(b)[None, :]).sum(0) + 1 for b in blocks])
