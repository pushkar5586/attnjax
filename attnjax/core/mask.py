import jax
import jax.numpy as jnp

import dataclasses
from dataclasses import replace as dc_replace
from functools import partial

from abc import ABC, abstractmethod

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
    r"""
    """


    infer : bool

    @abstractmethod
    def __init__(self, infer : bool = False, **kwargs):
        self.infer = infer
        raise NotImplementedError

    @abstractmethod
    def apply(self, S_mXn : Matrix) -> Matrix:
        r"""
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

    
    def set_infer_mode(self, infer : bool) -> "AttentionMaskBase":
        return dc_replace(obj=self, infer=infer)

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
    r"""Full Mask.
    
    Given a matrix of attention scores :math:`S_{m \times n}`, 
    a Full Attention allows the comparison of all the key vectors for sequence token at index `t` 
    with all the other tokens, where with indices <= `t` or > `t`

    ..note::
        
        Does not support inference mode.
    """

    infer : bool

    @abstractmethod
    def __init__(self, infer : bool = False, **kwargs):
        assert(not infer)
        self.infer = infer
        return
    
    @abstractmethod
    def apply(self, S_mXn : Matrix) -> Matrix:
        assert(not self.infer)
        # implement the masking logic to be run
        # during training forward passes
        return S_mXn        

    def set_infer_mode(self, infer : bool) -> "AttentionMaskBase":
        assert(not infer, "Cannot set the infer model to True for NoMask.")
        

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

    @abstractmethod
    def __init__(self, infer : bool = False, **kwargs):
        self.infer = infer
        return
    
    @abstractmethod
    def apply(self, S_mXn : Matrix) -> Matrix:
        if not self.infer:
            # implement the masking logic to be run
            # during training forward passes
            M_mXn = jnp.fromfunction(\
                function=lambda i, j: i <= j,\
                shape=S_mXn.shape\
            )
            return jnp.where(M_mXn, S_mXn, -jnp.inf)
        else:
            # implement the masking logic to be run
            # during the kv-cache-enabled inference.
            assert(S_mXn.shape[1] == 1)
            return S_mXn
        return











