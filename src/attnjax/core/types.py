import jax
import jax.numpy as jnp
from flax import nnx

from collections.abc import Callable


JAX_PRNG_KEY = jax.Array  # type hint to denote that a certain func arg is a jax PRNG key.

Array        = jax.Array          # shape = (n,)
ColumnVector = jax.Array          # shape = (n,1)
Matrix       = jax.Array          # shape = (n,m)
Tensor       = jax.Array          # shape = (n,m,...)

Sequence_t = Matrix
SequenceBatch_t = Tensor
MatrixRowwiseSoftmax_t = Callable[[Matrix], Matrix]
MatrixRowwiseLogSoftmax_t = Callable[[Matrix], Matrix]



class Constant(nnx.Variable):
    pass  
##END_CLASS

class Zero(nnx.Variable):
    def __init__(self, shape, dtype):
        super().__init__(jnp.zeros(shape), dtype=dtype)
##END_CLASS