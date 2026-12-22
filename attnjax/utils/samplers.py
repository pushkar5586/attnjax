import jax
import jax.numpy as jnp

from ..core.types import (\
    JAX_PRNG_KEY,\
    Vector,\
)

def sample_tokens(jax_prng_key : JAX_PRNG_KEY, p_N : Vector, n : int) -> Vector:
    r"""
    """

    cdf_N = jnp.cumsum(p_N)
    u = jax.random.uniform(key=jax_prng_key, minval=0.0, maxval=1.0, shape=n)
    x_n = jnp.searchsorted(cdf_N, u)
    return x_n


