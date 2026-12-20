"""Local, independently checked Bonsai training. GPU imports stay in the MLX worker."""

import math


def validate_sampling(sampling):
    """Same stochastic support contract at admission and in the sampler."""
    if (
        not isinstance(sampling, dict)
        or set(sampling) != {"temp", "top_p", "min_p", "top_k"}
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in sampling.values())
        or not 0 < sampling["top_p"] <= 1
        or sampling["temp"] <= 0
        or sampling["min_p"] != 0
        or type(sampling["top_k"]) is not int
        or sampling["top_k"] < 2
    ):
        raise ValueError("Expected stochastic top-p/top-k Bonsai sampling")
