import jax
import jax.numpy as jnp

from ..core.types import (\
    JAX_PRNG_KEY,\
    Array,\
)

def sample_tokens(jax_prng_key : JAX_PRNG_KEY, p_N : Array, n : int) -> Array:
    r"""Randomly sample (with replacement) `n` items from
    the set :math:`{0, 2,..., N-1}` given the probability
    of drawing `i` from the set is given by :math:`p_N[i]`.
    """

    cdf_N = jnp.cumsum(p_N)
    u_n = jax.random.uniform(jax_prng_key, shape=n)      # u in [0, 1)
    r_n = cdf_N[-1] * (1.0 - u_n)                        # r in (0, cdf_N[-1]]
    x_n = jnp.searchsorted(cdf_N, r_n)                   # side="left"
    return x_n