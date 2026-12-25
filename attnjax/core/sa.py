r"""Single Attention Map.
    
All notations and implementations follow the description outlined in the following paper:
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)
"""
import jax
import jax.numpy as jnp
from flax import nnx

import dataclasses
from dataclasses import replace as dc_replace

from functools import partial

from ..utils.checks import jaxassert

from typing import Optional, Type, Callable
from .types import (\
    JAX_PRNG_KEY,\
    Sequence_t,\
    MatrixSoftmax_t,\
    Zero,\
    Array,\
    ColumnVector,\
    Matrix,\
)
from .tensorbuf import TensorBuf, alloc_tensor_buf
from .kv_cache import KVCache
from .mask import (\
    AttentionMaskBase,\
    CausalSequenceAttentionMask,\
)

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
        param_dtype : Optional[Type] = jnp.float32,\
        matrix_softmax : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init : Optional[Callable] = default_param_init,\
    ):
        r"""Initilize a Single Attention Map.

        Args:
            d_x:
                (int) the dimension of token vectors in the primary sequence (refered to by `X`).
            d_z:
                (int) the dimension of token vectors in the context sequence (refered to by `Z`).
                (Note: In case of self-attention, Z is the same as X.)
            d_attn:
                (int) the dimenion of the key and the query vectors obtained from, respectively, the primary
                and the context sequences. This is the dimension of the space in which the input token-vectors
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

        self.param_dtype = param_dtype


        k1, k2, k3, k4, k5, k6 = jax.random.split(jax_prng_key, 6)

        def _init_params(jax_prng_key, shape, dtype=self.param_dtype):
            return nnx.Param(param_init(jax_prng_key, shape, dtype))
        
        self.Wq_dattnXdx = _init_params(k1, shape=(self.dattn, self.dx))
        self.bq_dattnX1  = _init_params(k2, shape=(self.dattn,1)) if self.use_bias_q\
                            else Zero(shape=(self.dattn,1), dtype=self.param_dtype)

        self.Wk_dattnXdz = _init_params(k3, shape=(self.dattn, self.dz))
        self.bk_dattnX1  = _init_params(k4, shape=(self.dattn,1)) if self.use_bias_k\
                            else Zero(shape=(self.dattn,1), dtype=self.param_dtype)

        self.Wv_doutXdz  = _init_params(k5, shape=(self.dout, self.dz))
        self.bv_doutX1   = _init_params(k6, shape=(self.dout,1)) if self.use_bias_v\
                            else Zero((self.dout,1), dtype=self.param_dtype)

        self.matrix_softmax_f = matrix_softmax
        return

    def init_kv_cache(self,\
        init_buffer_size : int,\
        max_buffer_size : int,\
        prealloc_cache : bool,\
        is_Z_static : bool,\
    ) -> "KVCacheSA":
        return KVCacheSA.init(\
            init_buffer_size=init_buffer_size,\
            max_buffer_size=max_buffer_size,\
            prealloc_cache=prealloc_cache,\
            is_Z_static=is_Z_static,\
            d_attn=self.dattn,\
            d_out=self.dout,\
            dtype=self.param_dtype,\
        )

    @staticmethod
    def reset_kv_cache(kv_cache : "KVCacheSA") -> "KVCacheSA":
        return kv_cache.reset()

    def _get_QKV(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheSA"] = None,\
    ) -> tuple[\
        Matrix | ColumnVector,\
        Matrix | tuple[Matrix, int],\
        Matrix | tuple[Matrix, int],\
        "KVCacheSA"\
    ]:
        r"""Get Query, Key and Value tensors.

        Args:
            X:
                A :math:`d_x \times l_x` matrix containing the `primary` sequence X.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Z:
                A :math:`d_z \times l_z` matrix containing the `context` sequence Z.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            V:
                (optional) A :math:`d_out \times l_x` matrix containing the `value` sequence to be used.
                The columns denote the embedding vectors, and the sequence reads from
                left to right. This is more useful in training a retrival-augmented model, or, 
                when the value sequence is not necessarily constructable from the input primary and context
                sequences.
        
            kv_cache:
                KV cache for this multi-headed attention layer; used when running it in "inference" mode.

                `None` when running the attention in training mode; else `not None` when in inference mode.
        """

        def _get_kv(Z_dzXlz, V_doutXlz):
            K_dattnXlz = self.Wk_dattnXdz @ Z_dzXlz + self.bk_dattnX1
            if V_doutXlz is None:
                V_doutXlz = self.Wv_doutXdz @ Z_dzXlz + self.bv_doutX1
            return K_dattnXlz, V_doutXlz

        if kv_cache is None:
            X_dxXlx = X
            Z_dzXlz = Z
            V_doutXlz = V
        
            Q_dattnXlx = self.Wq_dattnXdx @ X_dxXlx + self.bq_dattnX1
            K_dattnXlz, V_doutXlz = _get_kv(Z_dzXlz=Z_dzXlz, V_doutXlz=V_doutXlz)
            return Q_dattnXlx, K_dattnXlz, V_doutXlz, None
        else:
            # in inference mode.
            
            # Z may or may not be the same as X (as in the case of self-attention), and Z may or may not be static (unlike the
            # case in seq2seq models). So, think of how to handle a static and a non-static Z in the KV cache. A non-static Z is already
            # handled in the current code of the KV cache, but a static Z needs a different handling as its keys and values do not 
            # change across the consecutive steps of the autoregressive generation of a sampled sequence.

            def _init_empty_cache(kv_cache : "KVCacheSA") -> "KVCacheSA":
                # 1. compute the keys and values for the Z sequence
                Z_dzXlz = Z
                V_doutXlz = V
                K_dattnXlz, V_doutXlz = _get_kv(Z_dzXlz=Z_dzXlz, V_doutXlz=V_doutXlz)
                #2. store them in the cache
                kv_cache = kv_cache.add_batch(keys=K_dattnXlz, values=V_doutXlz)
                return kv_cache

            def _update_cache(kv_cache: "KVCacheSA") -> "KVCacheSA":
                jaxassert(Z.shape[1]==1)
                if V is not None: jaxassert(V.shape[1] == 1)
                Z_dzX1 = Z
                V_doutX1 = V
                K_dattnX1, V_doutX1 = _get_kv(Z_dzXlz=Z_dzX1, V_doutXlz=V_doutX1)
                # let's also udpdate the kv cache
                kv_cache = kv_cache.add(key=K_dattnX1[:, 0], value=V_doutX1[:, 0])
                return kv_cache

            kv_cache = jax.lax.cond(\
                kv_cache.is_Z_static,
                lambda _kvc: jax.lax.cond(\
                    kv_cache.is_empty(),\
                    _init_empty_cache,\
                    lambda z: z,\
                    _kvc\
                ),\
                _update_cache,
                kv_cache
            )

            # get key and value tensors.
            (K_dattnXlz, K_cptr), (V_doutXlz, V_cptr) = kv_cache.get()

            # get key for the latest token
            jaxassert(X.shape[1] == 1)
            X_dxX1 = X
            Q_dattnX1 = self.Wq_dattnXdx @ X_dxX1 + self.bq_dattnX1
            
            return Q_dattnX1, (K_dattnXlz, K_cptr), (V_doutXlz, V_cptr), kv_cache
        #END_IF
        return

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheSA"] = None,\
    ) -> Sequence_t | tuple[Sequence_t, "KVCacheSA"]:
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
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used.
            
            V:
                (optional) A :math:`d_out \times l_x` matrix containing the `value` sequence to be used.
                The columns denote the embedding vectors, and the sequence reads from
                left to right. This is more useful in training a retrival-augmented model, or, 
                when the value sequence is not necessarily constructable from the input primary and context
                sequences.
        
            kv_cache:
                KV cache for this single attention layer; used when running it in "inference" mode.

                `None` when running the attention in training mode; else `not None` when in inference mode.

        Returns:
            When `kv_cache is None`:
            :math:`d_out \times l_x` matrix containing the `value` sequence returned by applying the Attention
            map.

            When `kv_cache is not None`:
            :math:`d_out \times 1` vector containing the `value` sequence returned by applying the Attention map to the
            input X and Z. And, the updated KV cache.

        """

        if kv_cache is None:
            jaxassert( not Mask.isin_infer_mode() )
            Q, K, V, _ = self._get_QKV(X=X, Z=Z, V=V)
        else:
            jaxassert( Mask.isin_infer_mode() )

            # **NOTE**
            # Assert: do not support static Z in kv cache with causal masks.
            if isinstance(Mask, CausalSequenceAttentionMask):
                jaxassert(jnp.logical_not(kv_cache.is_Z_static))
            
            Q, (K, Kcptr), (V, Vcptr), kv_cache = self._get_QKV(X=X, Z=Z, V=V, kv_cache=kv_cache)

        Q_dattnXlx = Q
        K_dattnXlz = K
        V_doutXlz  = V

        S_lzXlx = K_dattnXlz.T @ Q_dattnXlx / jnp.sqrt(self.dattn)

        if kv_cache is not None:
            jaxassert(S_lzXlx.shape[1] == 1)
            M_lzXlx = jnp.fromfunction(lambda i, j: jnp.where(i < Kcptr, 1, -jnp.inf), shape=S_lzXlx.shape)
            # can't simply do s = s * m since 0 * -jnp.inf = nan instead of -jnp.inf that we want.
            S_lzXlx = jnp.where(jnp.isneginf(M_lzXlx), M_lzXlx, S_lzXlx) 

        S_lzXlx = Mask.apply(S_mXn=S_lzXlx)
        softmax_logits_lzXlx = self.matrix_softmax_f(S_lzXlx)
        Vtilda_doutXlx = V_doutXlz @ softmax_logits_lzXlx

        if kv_cache is None:
            return Vtilda_doutXlx
        else:
            return Vtilda_doutXlx, kv_cache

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
        jaxassert("d_z" not in kwargs.keys())
        super().__init__(d_x=d_x, d_z=d_x, d_attn=d_attn, d_out=d_out, **kwargs)

    def __call__(self, 
        X : Sequence_t,\
        Mask : AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheSA"] = None,\
    ):
        r"""Apply the Self-Attention map.
        
        See the docstring of AttentionBase.__call__().

        ..note::
        
            Argument `Z` is no longer required as there is no separate context sequence.

        """
        return super().__call__(X=X, Z=X, Mask=Mask, V=V, kv_cache=kv_cache)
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
        kv_cache : Optional["KVCacheSA"] = None,\
    ):
        r"""Apply the Cross-Attention map.

        See the docstring of AttentionBase.__call__().
        """
        return super().__call__(X=X, Z=Z, Mask=Mask, V=V, kv_cache=kv_cache)
##END_CLASS

#------------------------------------------------------

@partial(jax.tree_util.register_dataclass,
            data_fields=["buff_K_dattnXlz", "buff_V_doutXlz", "is_Z_static"],
            meta_fields=[],
        )
@dataclasses.dataclass(frozen=True)
class KVCacheSA(KVCache):
    r"""KV Cache for Single Attention
    """

    buff_K_dattnXlz : TensorBuf
    buff_V_doutXlz  : TensorBuf

    is_Z_static     : bool


    @staticmethod
    def init(\
        init_buffer_size : int,\
        max_buffer_size : int,\
        prealloc_cache : bool,\
        #---------**kwargs-----------------
        is_Z_static : bool,\
        d_attn : int,\
        d_out : int,\
        dtype : Type = jnp.float32,\
    ):
        jaxassert(init_buffer_size <= max_buffer_size)
        
        buff_K_dattnXlz = alloc_tensor_buf(shape=(d_attn,),\
            init_len=init_buffer_size, max_len=max_buffer_size,\
            prealloc=prealloc_cache, dtype=dtype,\
        )
        buff_V_doutXlz = alloc_tensor_buf(shape=(d_out,),\
            init_len=init_buffer_size, max_len=max_buffer_size,\
            prealloc=prealloc_cache, dtype=dtype,\
        )
        return KVCacheSA(
            buff_K_dattnXlz=buff_K_dattnXlz,
            buff_V_doutXlz=buff_V_doutXlz,
            is_Z_static=is_Z_static,
        )

    def is_empty(self) -> bool:
        return jnp.logical_and(\
            self.buff_K_dattnXlz.is_empty(),\
            self.buff_V_doutXlz.is_empty()\
        )

    def get(self) -> tuple[tuple[Matrix, int], tuple[Matrix, int]]:
        return self.buff_K_dattnXlz.get(), self.buff_V_doutXlz.get()

    def add(self, key : Array, value : Array) -> "KVCacheSA":
        return dc_replace(self,\
            buff_K_dattnXlz=self.buff_K_dattnXlz.add(value=key),\
            buff_V_doutXlz=self.buff_V_doutXlz.add(value=value),\
        )

    def add_batch(self, keys : Matrix, values : Matrix) -> "KVCacheSA":
        return dc_replace(self,\
            buff_K_dattnXlz=self.buff_K_dattnXlz.add_batch(values=keys),\
            buff_V_doutXlz=self.buff_V_doutXlz.add_batch(values=values),\
        )

    def reset(self) -> "KVCacheSA":
        return dc_replace(self,\
            buff_K_dattnXlz=self.buff_K_dattnXlz.reset(),\
            buff_V_doutXlz=self.buff_V_doutXlz.reset(),\
        )
#END_CLASS