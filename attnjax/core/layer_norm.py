r"""Layer Norm.
    
All notations and implementations follow the description outlined in the following paper:
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)
"""

import jax
import jax.numpy as jnp
from flax import nnx

from functools import partial

from .types import (\
    Vector,\
)


default_param_init = jax.nn.initializers.lecun_normal()

class LayerNorm(nnx.Module):
    r"""Layer Norm with learnable parameters.

    All the notations and implementation follows ``Algorithm 6`` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        d_e : int,\
        rngs : nnx.Rngs,\
        param_dtype=jnp.float32,\
        param_init = default_param_init,\
    ):
        r"""Initialize a Layer Norm.

        Args:
            d_e:
                (int) the dimention of the activations' vector to be layer-normed.
            rngs:
                (nnx.Rngs) is an nnx PRNG generator object. It should contain a stream named `params`.
            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters.
            param_init:
                An initializer function, used to initialize the learnable params of this layer with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """

        self.de = d_e

        self.gamma = nnx.Param(param_init(rngs.params(), (self.de, ), param_dtype))
        self.beta  = nnx.Param(param_init(rngs.params(), (self.de, ), param_dtype))
        return

    def __call__(self, e : Vector) -> Vector:
        r"""Apply the Layer norm to a given input vector of shape (d_e,).

        Args:
            e:
                A vector of shape (d_e,)
        """
        m  = jnp.mean(e)
        nu = jnp.sum((e - m)**2) / self.de
        e_hat = ((e - m)/jnp.sqrt(nu))*self.gamma + self.beta
        return e_hat
##END_CLASS


class RMSNorm(LayerNorm):
    def __init__(self,\
        d_e : int,\
        rngs : nnx.Rngs,\
        param_dtype=jnp.float32,\
        param_init = default_param_init,\
    ):
        r"""Root-Mean Squar Layer Norm.

        This layer sets m = \beta = 0 (as used in the generic Layer Norm).
        """
        self.de = d_e
        self.gamma = nnx.Param(param_init(rngs.params(), (self.de, ), param_dtype))

    def __call__(self, e: Vector) -> Vector:
        r"""Apply the RMSNorm.
        """
        nu = jnp.sum(e**2) / self.de
        e_hat = (e/jnp.sqrt(nu))*self.gamma
        return e_hat