"""Independent-attempt probabilities for a single task, model and scaffold.

The input is the observed fraction of successes in five attempts. For arrays,
apply these functions elementwise before averaging tasks or comparing arms.
"""


def pass_at_k(p, k=5):
    """Pass@k, the probability of at least one success."""
    return 1 - (1 - p) ** k


def pass_pow_k(p, k=5):
    """Pass^k, the probability of success on every attempt."""
    return p**k
