import jax
import jax.numpy as jnp
from flax import nnx

from collections.abc import Callable


JAX_PRNG_KEY = jax.Array

Vector = jax.Array
Matrix = jax.Array
Tensor3D = jax.Array

Sequence_t = Matrix
SequenceBatch_t = Tensor3D
AttentionMask_t = Matrix
MatrixSoftmax_t = Callable[[Matrix], Matrix]



class Constant(nnx.Variable):
    pass  
##END_CLASS

class Zero(nnx.Variable):
    def __init__(self, shape, dtype):
        super().__init__(jnp.zeros(shape), dtype=dtype)
##END_CLASS