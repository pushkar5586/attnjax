import jax
import jax.numpy as jnp

import dataclasses
from dataclasses import replace as dc_replace
from functools import partial

from abc import ABC, abstractmethod

from ..utils.checks import jaxassert

from typing import Optional
from .types import (\
    Matrix,\
)

@partial(jax.tree_util.register_dataclass,
            data_fields=['infer'],
            meta_fields=[],
        )
@dataclasses.dataclass(frozen=True)
class AttentionMaskBase(ABC):
    r"""Base class for encapsulating the masking logic used in 
    the Attention mechanism.

    New masks are created using the static member function: `init()`.

    We support two modes of masking: (a) one used during training, identified by `self.index=False`
    and, (b) the second used during inference, identified by `self.index=True`.

    A member function exists to toggle the mode of the mask: `set_infer_mode()`.

    And, another member function exists to check wherther the mask is in `infer` mode: `isin_infer_mode()`.
    """


    infer : bool

    @staticmethod
    @abstractmethod
    def init(infer : bool = False, **kwargs):
        #return AttentionMaskBase(infer=infer, ...)
        raise NotImplementedError

    @abstractmethod
    def apply(self, S_mXn : Matrix) -> Matrix:
        r"""Encapsulated the masking logic.

        The output of this function is meant to be fed directly to a softmax-like function.

        Args:
            S_mXn:
                Usually a 2-D array of attention scores onto which the
                masking logic is to be applied.

                All the entries that are masked are set to `-jnp.inf` for the downstream
                softmax calculations to compute a `0` softmax weight.        
        Returns:
            The resulting masked attention scores.
        """

        if not self.infer:
            # implement the masking logic to be run
            # during training forward passes
            pass
        else:
            # implement the masking logic to be run
            # during the kv-cache-enabled inference.
            pass

        raise NotImplementedError

    @abstractmethod
    def fail_if_static_Z_allowed_not_allowed(self, is_Z_static):
        r"""If inference with static Z (the context sequence) is NOT ALLOWED,
        then, fail at this point. Else, pass as do a no-op
        """
        #jaxassert(jnp.logical_not(is_Z_static))
        raise NotImplementedError
    
    def set_infer_mode(self, infer : bool) -> "AttentionMaskBase":
        return dc_replace(self, infer=infer)

    def isin_infer_mode(self) -> bool:
        return self.infer
##END_CLASS

#------------------------------------------------------------------

@partial(jax.tree_util.register_dataclass,
            data_fields=['infer'],
            meta_fields=[],
        )
@dataclasses.dataclass(frozen=True)
class FullAttentionMask(AttentionMaskBase):
    r"""Full Attention Mask - pay attention to the full attention scores.
    
    Given a matrix of attention scores :math:`S_{m \times n}`, 
    a Full Attention allows the comparison of all the key vectors for sequence token at index `t` 
    with all the other tokens, where with indices <= `t` or > `t`

    """

    infer : bool

    @staticmethod
    def init(infer : bool = False, **kwargs):
        jaxassert(not infer)
        return FullAttentionMask(infer=infer)
    
    def apply(self, S_mXn : Matrix) -> Matrix:
        # implement the masking logic to be run
        # during training forward passes
        def f1(S_mXn):
            return S_mXn
        def f2(S_mXn):
            jaxassert(S_mXn.shape[1] == 1)
            return S_mXn
        return jax.lax.cond(\
            jnp.logical_not(self.infer),\
            f1,
            f2,
            S_mXn
        )

    def fail_if_static_Z_allowed_not_allowed(self, is_Z_static):
        # yes, inference with a static Z (context sequence) is allowed with this mask. 
        # so, KV caches with is_Z_static=True are allowed with this mask.
        pass

#------------------------------------------------------------------

@partial(jax.tree_util.register_dataclass,
            data_fields=['infer'],
            meta_fields=[],
        )
@dataclasses.dataclass(frozen=True)
class CausalSequenceAttentionMask(AttentionMaskBase):
    r"""Causal or the Autoregressive Sequence Modeling Attenton Mask.
    
    Given a matrix of attention scores :math:`S_{m \times n}`, 
    an autoregressive sequence modeling attention mask LIMITS the
    comparison of key vectors for sequence token at index `t` 
    to only tokens with indices <= `t`.
    """

    infer : bool

    @staticmethod
    def init(infer : bool = False, **kwargs):
        return CausalSequenceAttentionMask(infer=infer)
    
    def apply(self, S_mXn : Matrix) -> Matrix:
        def f1(S_mXn):
            # implement the masking logic to be run
            # during training forward passes
            M_mXn = jnp.fromfunction(\
                function=lambda i, j: i <= j,\
                shape=S_mXn.shape\
            )
            return jnp.where(M_mXn, S_mXn, -jnp.inf)
        def f2(S_mXn):
            # implement the masking logic to be run
            # during the kv-cache-enabled inference.
            jaxassert(S_mXn.shape[1] == 1)
            return S_mXn

        return jax.lax.cond(\
            jnp.logical_not(self.infer),\
            f1,
            f2,
            S_mXn
        )

    def fail_if_static_Z_allowed_not_allowed(self, is_Z_static):
        # no, inference with a static Z (context sequence) is NOT ALLOWED with this mask. 
        # so, KV caches with is_Z_static=True are NOT ALLOWED with this mask.
        jaxassert(jnp.logical_not(is_Z_static))






