r"""Multi-Headed Attention Map.
    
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
    AttentionMask_t,\
    MatrixSoftmax_t,\
    Zero,\
)


default_param_init = jax.nn.initializers.lecun_normal()

#------------------------------------------------------

class MultiHeadedAttentionBase(nnx.Module):
    r"""Computes multi-headed (masked) self- or cross- attention layer.

    All the notations and implementation follows ``Algorithm 5`` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)

    """

    def __init__(self,\
        h : int,\
        d_x : int,\
        d_z : int,\
        d_attn : int,\
        d_mid : int,\
        d_out : int,\
        jax_prng_key : JAX_PRNG_KEY,\
        use_bias_q : Optional[bool] = False,\
        use_bias_k : Optional[bool] = False,\
        use_bias_v : Optional[bool] = False,\
        use_bias_o : Optional[bool] = False,\
        param_dtype : Optional[Any] = jnp.float32,\
        matrix_softmax : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initialize the Multi-Headed Attention Map.

        Args:
            h:
                (int) number of heads in the multi-headed attention map.
            d_x:
                (int) the dimension of token vectors in the primary sequence (refered to by `X`).
            d_z:
                (int) the dimension of token vectors in the context sequence (refered to by `Z`).
                (Note: In case of self-attention, Z is the same as X.)
            d_attn:
                (int) the dimenion of the key and the query vectors obtained from, respectively, the primary
                and the context sequences. This is is the dimension of the space in which the input token-vectors
                are projected and their similarity ascertained in each of the Attention heads.
            d_mid:
                (int) the dimension of the output token-vectors obtained from each of the Attention heads.
            d_out:
                (int) the dimension of the output token-vectors obtained after applying this Multi-Headed Attention map.
            jax_prng_key:
                (jax.Array) is jax PRNG key generated using `jax.random.key(<seed>)`.
            use_bias_q:
                (bool) True if a bias term be used to obtain `query` vectors from the token vectors of the primary 
                sequence in each of the Attention Heads; else, False.
            use_bias_k:
                (bool) True if a bias term be used to obtain `key` vectors from the token vectors of the context
                sequence in each of the Attention Heads; else, False.
            use_bias_v:
                (bool) True if a bias term be used to obtain `value` vectors from the token vectors of the context
                sequence in each of the Attention Heads; else, False.
            use_bias_o:
                (bool) True if a bias term be used to obtain `output` vectors from the `value` vectors output by each 
                of the Attention Heads; else, False.
            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters of the
                Multi-Headed Attention map.
            matrix_softmax:
                A function that performs a softmax-style transformation on an input matrix A_nXm, as is defined as:

                .. math::
                    
                    \text{softmax}(A)[i, j] := \frac{\exp(A[i, j])}{\sum_k \exp(A[k, j])}
                
            param_init:
                An initializer function, used to initialize the learnable params of this Attention map with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """
        self.h = h # number of heads.
        self.dx = d_x
        self.dz = d_z
        self.dattn = d_attn
        self.dmid = d_mid
        self.dout = d_out

        self.use_bias_q = use_bias_q
        self.use_bias_k = use_bias_k
        self.use_bias_v = use_bias_v
        self.use_bias_o = use_bias_o


        jprngkeys = jax.random.split(jax_prng_key, 8)

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))

        self.Wq_hXdattnXdx = _init_params(jprngkeys[0], shape=(self.h, self.dattn, self.dx))
        self.bq_hXdattn    = _init_params(jprngkeys[1], shape=(self.h, self.dattn,1)) if self.use_bias_q\
                                else Zero(shape=(self.h, self.dattn,1), dtype=param_dtype)

        self.Wk_hXdattnXdz = _init_params(jprngkeys[2], shape=(self.h, self.dattn, self.dz))
        self.bk_hXdattn    = _init_params(jprngkeys[3], shape=(self.h, self.dattn,1)) if self.use_bias_k\
                                else Zero(shape=(self.h, self.dattn,1), dtype=param_dtype)

        self.Wv_hXdmidXdz  = _init_params(jprngkeys[4], shape=(self.h, self.dmid, self.dz))
        self.bv_hXdmid     = _init_params(jprngkeys[5], shape=(self.h, self.dmid,1)) if self.use_bias_v\
                                else Zero(shape=(self.h, self.dmid,1), dtype=param_dtype)

        self.dk = self.h*self.dmid
        self.Wo_doutXdk = _init_params(jprngkeys[6], shape=(self.dout, self.dk))
        self.bo_dout    = _init_params(jprngkeys[7], shape=(self.dout,1)) if self.use_bias_o\
                            else Zero(shape=(self.dout,1), dtype=param_dtype)

        self.matrix_softmax_f = matrix_softmax
        return

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask : AttentionMask_t,\
        V : Optional[Sequence_t] = None,\
    ):
        r"""Apply the Multi-Headed Attention Map.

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
            :math:`d_out \times l_x` matrix containing the `value` sequence returned by applying the
            Multi-Headed Attention map.
        """
        X_dxXlx = X
        Z_dzXlz = Z
        Mask_lzXlx = Mask
        V_dmidXlz = V

        Q_hXdattnXlx = self.Wq_hXdattnXdx @ X_dxXlx + self.bq_hXdattn
        K_hXdattnXlz = self.Wk_hXdattnXdz @ Z_dzXlz + self.bk_hXdattn
        if V_dmidXlz is None:
            V_hxdmidXlz = self.Wv_hXdmidXdz @ Z_dzXlz + self.bv_hXdmid
        else:
            V_hxdmidXlz = jnp.concatenate([V_dmidXlz[None, :, :] for _ in range(self.h)], axis=0)

        S_hXlzXlx = jax.vmap(\
            lambda K_dattnXlz, Q_dattnXlx:\
                K_dattnXlz.T @ Q_dattnXlx,\
            in_axes=(0), out_axes=(0)\
        )(K_hXdattnXlz, Q_hXdattnXlx)

        S_hXlzXlx = jax.vmap(\
            lambda S_lzXlx, M_lzXlx:\
                jnp.where(M_lzXlx == 0, -jnp.inf, S_lzXlx),\
            in_axes=(0, None),\
            out_axes=(0),\
        )(S_hXlzXlx, Mask_lzXlx)

        S_hXlzXlx /= jnp.sqrt(self.dattn)

        softmax_logits_hXlzXlx = jax.vmap(\
            lambda S_lzXlx: self.matrix_softmax_f(S_lzXlx),\
            in_axes=(0), out_axes=(0)\
        )(S_hXlzXlx)

        Vtilda_hXdmidXlx = jax.vmap(\
            lambda V_dmidXlz, softmax_logits_lzXlx:\
                V_dmidXlz @ softmax_logits_lzXlx,\
            in_axes=(0, 0), out_axes=(0)\
        )(V_hxdmidXlz, softmax_logits_hXlzXlx)

        Y_dkXlx = jnp.reshape(Vtilda_hXdmidXlx, (self.dk, Vtilda_hXdmidXlx.shape[2]))
        Vtilda_doutXlx = self.Wo_doutXdk @ Y_dkXlx + self.bo_dout
        return Vtilda_doutXlx
##END_CLASS

#------------------------------------------------------

class MultiHeadedSelfAttention(MultiHeadedAttentionBase):
    r"""A derived class of `MultiHeadedAttentionBase` to computes a (masked) multi-headed self-attention.
    This is more of a convenience wrapper for expressing Multi-Headed Self-Attention.
    """

    def __init__(self,\
        h : int,\
        d_x : int, d_attn : int, d_mid : int,\
        d_out : int,\
        **kwargs,\
    ):
        r"""Initialize the Multi-Headed Self-Attnetion map.

        See the docstring of MultiHeadedAttentionBase.__init__().

        ..note::
        
            Argument `d_z` is no longer required as there is no separate context sequence.

        """
        assert("d_z" not in kwargs.keys())
        super().__init__(h=h, d_x=d_x, d_z=d_x, d_attn=d_attn, d_mid=d_mid, d_out=d_out, **kwargs)
        return

    def __call__(self,\
        X : Sequence_t,\
        Mask = AttentionMask_t,\
        V : Optional[Sequence_t] = None,\
    ):
        r"""Apply the Multi-Headed Self-Attention Map.

        See the docstring of MultiHeadedAttentionBase.__call__()

        ..note::
                
            Argument `Z` is no longer required as there is no separate context sequence.

        """
        return super().__call__(X=X, Z=X, Mask=Mask, V=V)
##END_CLASS

#------------------------------------------------------

class MultiHeadedCrossAttention(MultiHeadedAttentionBase):
    r"""A derived class of `MultiHeadedAttentionBase` to computes a (masked) multi-headed cross-attention.
    This is more of a convenience wrapper for expressing Multi-Headed Cross-Attention.
    """

    def __init__(self,\
        h : int,\
        d_x : int, d_z : int, d_attn : int, d_mid : int,\
        d_out : int,\
        **kwargs,\
    ):
        r"""Initialize the Multi-Headed Cross-Attnetion map.
        
        See the docstring of MultiHeadedAttentionBase.__init__().
        """
        super().__init__(h=h, d_x=d_x, d_z=d_z, d_attn=d_attn, d_mid=d_mid, d_out=d_out, **kwargs)
        return

    def __call__(self,
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask = AttentionMask_t,\
        V : Optional[Sequence_t] = None,\
    ):
        r"""Apply the Multi-Headed Cross-Attention map.

        See the docstring of MultiHeadedAttentionBase.__call__().
        """
        return super().__call__(X=X, Z=Z, Mask=Mask, V=V)
##END_CLASS