r"""Layer Norm.
    
All notations and implementations follow the description outlined in the following paper:
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)
"""

import jax
import jax.numpy as jnp
from flax import nnx

from typing import Optional, Any, Type
from .types import (\
    Array,\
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
        param_dtype : Optional[Type] = jnp.float32,\
    ):
        r"""Initialize a Layer Norm.

        Args:
            d_e:
                (int) the dimension of the activations' array to be layer-normed.
            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters.
        """

        self.de = d_e

        self.gamma = nnx.Param(jnp.ones(self.de, dtype=param_dtype))
        self.beta  = nnx.Param(jnp.zeros(self.de, dtype=param_dtype))
        return

    def __call__(self, e : Array) -> Array:
        r"""Apply the Layer norm to a given input array of shape (d_e,).

        Args:
            e:
                An array of shape (self.de,)
        
        Returns:
            An array of shape (self.de,)
        """
        m  = jnp.mean(e)
        nu = jnp.sum((e - m)**2) / self.de
        e_hat = ((e - m)/jnp.sqrt(nu))*self.gamma + self.beta
        return e_hat
##END_CLASS


class RMSNorm(nnx.Module):
    def __init__(self,\
        d_e : int,\
        param_dtype : Optional[Type] = jnp.float32,\
    ):
        r"""Root-Mean Squar Layer Norm.

        This layer sets m = \beta = 0 (as used in the generic Layer Norm).

        Args:
            d_e:
                (int) the dimension of the activations' array to be layer-normed.
            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters.
        """
        self.de = d_e
        self.gamma = nnx.Param(jnp.ones(self.de, dtype=param_dtype))

    def __call__(self, e: Array) -> Array:
        r"""Apply the RMSNorm.
        """
        nu = jnp.sum(e**2) / self.de
        e_hat = (e/jnp.sqrt(nu))*self.gamma
        return e_hat