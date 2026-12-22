r"""Single Attention Map.
    
All notations and implementations follow the description outlined in the following paper:
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)
"""
import jax
import jax.numpy as jnp
from flax import nnx

from functools import partial

from typing import Optional, Any
from .types import (\
    JAX_PRNG_KEY,\
    Sequence_t,\
    MatrixSoftmax_t,\
    Zero,\
)
from .mask import AttentionMaskBase

default_param_init = jax.nn.initializers.lecun_normal()


#------------------------------------------------------

class AttentionBase(nnx.Module):
    r"""Computes a single (masked) self- or cross- attention head.
    
    All the notations and implementation follows ``Algorithm 4`` presented in the following paper:
    
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        d_x : int,\
        d_z : int,\
        d_attn : int,\
        d_out : int,\
        jax_prng_key : JAX_PRNG_KEY,\
        use_bias_q : Optional[bool] = False,\
        use_bias_k : Optional[bool] = False,\
        use_bias_v : Optional[bool] = False,\
        param_dtype : Optional[Any] = jnp.float32,\
        matrix_softmax : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initilize an Attention Map.

        Args:
            d_x:
                (int) the dimension of token vectors in the primary sequence (refered to by `X`).
            d_z:
                (int) the dimension of token vectors in the context sequence (refered to by `Z`).
                (Note: In case of self-attention, Z is the same as X.)
            d_attn:
                (int) the dimenion of the key and the query vectors obtained from, respectively, the primary
                and the context sequences. This is is the dimension of the space in which the input token-vectors
                are projected and their similarity ascertained.
            d_out:
                (int) the dimension of the output token-vectors obtained after applying this Attention map.
            jax_prng_key:
                (jax.Array) is a jax PRNG key, typically generated using `jax.random.key(<seed>)`.
            use_bias_q:
                (bool) True if a bias term be used to obtain `query` vectors from the token vectors of the primary 
                sequence; else, False.
            use_bias_k:
                (bool) True if a bias term be used to obtain `key` vectors from the token vectors of the context
                sequence; else, False.
            use_bias_v:
                (bool) True if a bias term be used to obtain `value` vectors from the token vectors of the context
                sequence; else, False.
            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters of the Attention
                map.
            matrix_softmax:
                A function that performs a softmax-style transformation on an input matrix A_nXm, as is defined as:

                .. math::
                    
                    \text{softmax}(A)[i, j] := \frac{\exp(A[i, j])}{\sum_k \exp(A[k, j])}
                
            param_init:
                An initializer function, used to initialize the learnable params of this Attention map with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """
        self.dx    = d_x
        self.dz    = d_z
        self.dattn = d_attn
        self.dout  = d_out

        self.use_bias_q = use_bias_q
        self.use_bias_k = use_bias_k
        self.use_bias_v = use_bias_v


        k1, k2, k3, k4, k5, k6 = jax.random.split(jax_prng_key, 6)

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))
        
        self.Wq_dattnXdx = _init_params(k1, shape=(self.dattn, self.dx))
        self.bq_dattn    = _init_params(k2, shape=(self.dattn,1)) if self.use_bias_q\
                            else Zero(shape=(self.dattn,1), dtype=param_dtype)

        self.Wk_dattnXdz = _init_params(k3, shape=(self.dattn, self.dz))
        self.bk_dattn    = _init_params(k4, shape=(self.dattn,1)) if self.use_bias_k\
                            else Zero(shape=(self.dattn,1), dtype=param_dtype)

        self.Wv_doutXdz  = _init_params(k5, shape=(self.dout, self.dz))
        self.bv_dout     = _init_params(k6, shape=(self.dout,1)) if self.use_bias_v\
                            else Zero((self.dout,1), dtype=param_dtype)

        self.matrix_softmax_f = matrix_softmax
        return

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
    ):
        r"""Apply the Attention map.

        Args:
            X:
                A :math:`d_x \times l_x` matrix containing the `primary` sequence X.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Z:
                A :math:`d_z \times l_z` matrix containing the `context` sequence Z.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Mask:
                A :math:`l_z \times l_x` matrix denoting the ``Attention Mask`` to be used.
                Each element of the matrix is either 0 or 1.
            
            V:
                (optional) A :math:`d_out \times l_x` matrix containing the `value` sequence to be used.
                The columns denote the embedding vectors, and the sequence reads from
                left to right. This is more useful in training a retrival-augmented model, or, 
                when the value sequence is not necessarily constructable from the input primary and context
                sequences.
        
        Returns:
            :math:`d_out \times l_x` matrix containing the `value` sequence returned by applying the Attention
            map.
        """

        X_dxXlx = X
        Z_dzXlz = Z
        Mask_lzXlx = Mask
        V_doutXlz = V
    
        Q_dattnXlx = self.Wq_dattnXdx @ X_dxXlx + self.bq_dattn
        K_dattnx1z = self.Wk_dattnXdz @ Z_dzXlz + self.bk_dattn

        if V_doutXlz is None:
            V_doutXlz = self.Wv_doutXdz @ Z_dzXlz + self.bv_dout
            
        S_lzXlx = K_dattnx1z.T @ Q_dattnXlx
        S_lzXlx = jnp.where(Mask_lzXlx == 0, -jnp.inf, S_lzXlx)
        S_lzXlx /= jnp.sqrt(self.dattn)

        softmax_logits_lzXlx = self.matrix_softmax_f(S_lzXlx)
        return V_doutXlz @ softmax_logits_lzXlx
##END_CLASS

#------------------------------------------------------

class SelfAttention(AttentionBase):
    r"""A derived class of `AttentionBase` to computes a single (masked) self-attention head.
    This is more of a convenience wrapper for expressing Self-Attention Heads.
    """

    def __init__(self, d_x : int, d_attn : int, d_out : int, **kwargs):
        r"""Initialize a single self-attention head.

        See the docstring of AttentionBase.__init__().

        ..note::

            Argument `d_z` is no longer required as there is no separate context sequence.
        """
        assert("d_z" not in kwargs.keys())
        super().__init__(d_x=d_x, d_z=d_x, d_attn=d_attn, d_out=d_out, **kwargs)

    def __call__(self, 
        X : Sequence_t,\
        Mask : AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
    ):
        r"""Apply the Self-Attention map.
        
        See the docstring of AttentionBase.__call__().

        ..note::
        
            Argument `Z` is no longer required as there is no separate context sequence.

        """
        return super().__call__(X=X, Z=X, Mask=Mask, V=V)
##END_CLASS

#------------------------------------------------------

class CrossAttention(AttentionBase):
    r"""A derived class of `AttentionBase` to computes a single (masked) cross-attention head.
    This is more of a convenience wrapper for expressing Cross-Attention Heads.
    """

    def __init__(self, d_x : int, d_z : int, d_attn : int, d_out : int, **kwargs):
        r"""Initialize a single cross-attention head.
        
        See the docstring of AttentionBase.__init__().
        """
        super().__init__(d_x=d_x, d_z=d_z, d_attn=d_attn, d_out=d_out, **kwargs)

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
    ):
        r"""Apply the Cross-Attention map.

        See the docstring of AttentionBase.__call__().
        """
        return super().__call__(X=X, Z=Z, Mask=Mask, V=V)
##END_CLASS