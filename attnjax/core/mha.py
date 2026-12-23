r"""Multi-Headed Attention Map.
    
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

from typing import Optional, Any
from .types import (\
    JAX_PRNG_KEY,\
    Sequence_t,\
    MatrixSoftmax_t,\
    Zero,\
    Vector,\
    Matrix,\
    Tensor,\
)
from .kv_cache import KVCache
from .mask import AttentionMaskBase


default_param_init = jax.nn.initializers.lecun_normal()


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

        self.param_dtype = param_dtype


        jprngkeys = jax.random.split(jax_prng_key, 8)

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))

        self.Wq_hXdattnXdx = _init_params(jprngkeys[0], shape=(self.h, self.dattn, self.dx))
        self.bq_hXdattnX1    = _init_params(jprngkeys[1], shape=(self.h, self.dattn,1)) if self.use_bias_q\
                                else Zero(shape=(self.h, self.dattn,1), dtype=self.param_dtype)

        self.Wk_hXdattnXdz = _init_params(jprngkeys[2], shape=(self.h, self.dattn, self.dz))
        self.bk_hXdattnX1    = _init_params(jprngkeys[3], shape=(self.h, self.dattn,1)) if self.use_bias_k\
                                else Zero(shape=(self.h, self.dattn,1), dtype=self.param_dtype)

        self.Wv_hXdmidXdz  = _init_params(jprngkeys[4], shape=(self.h, self.dmid, self.dz))
        self.bv_hXdmidX1     = _init_params(jprngkeys[5], shape=(self.h, self.dmid,1)) if self.use_bias_v\
                                else Zero(shape=(self.h, self.dmid,1), dtype=self.param_dtype)

        self.dk = self.h*self.dmid
        self.Wo_doutXdk = _init_params(jprngkeys[6], shape=(self.dout, self.dk))
        self.bo_doutX1    = _init_params(jprngkeys[7], shape=(self.dout,1)) if self.use_bias_o\
                            else Zero(shape=(self.dout,1), dtype=self.param_dtype)

        self.matrix_softmax_f = matrix_softmax
        return

    def init_kv_cache(self,\
            init_buffer_size : int,\
            max_buffer_size : int,\
            prealloc_cache : bool,\
            is_Z_static : bool,\
        ) -> "KVCacheMHA":
        return KVCacheMHA(\
            init_buffer_size=init_buffer_size,\
            max_buffer_size=max_buffer_size,\
            prealloc_cache=prealloc_cache,\
            is_Z_static=is_Z_static,\
            h=self.h,\
            d_attn=self.dattn,\
            d_mid=self.dmid,\
            dtype=self.param_dtype,\
        )

    @staticmethod
    def reset_kv_cache(kv_cache : "KVCacheMHA") -> "KVCacheMHA":
        return kv_cache.reset()

    def _get_QKV(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheMHA"] = None,\
    ) -> tuple[Tensor, Tensor, Tensor, "KVCacheMHA"]:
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

        if kv_cache is None:
            # in training mode.

            X_dxXlx = X
            Z_dzXlz = Z
            V_dmidXlz = V

            Q_hXdattnXlx = self.Wq_hXdattnXdx @ X_dxXlx + self.bq_hXdattnX1
            K_hXdattnXlz = self.Wk_hXdattnXdz @ Z_dzXlz + self.bk_hXdattnX1
            if V_dmidXlz is None:
                V_hxdmidXlz = self.Wv_hXdmidXdz @ Z_dzXlz + self.bv_hXdmidX1
            else:
                V_hxdmidXlz = jnp.concatenate([V_dmidXlz[None, :, :] for _ in range(self.h)], axis=0)

            return Q_hXdattnXlx, K_hXdattnXlz, V_hxdmidXlz, None

        else:
            # in inference mode.

            # Z may or may not be the same as X (as in the case of self-attention), and Z may or may not be static (unlike the
            # case in seq2seq models). So, think of how to handle a static and a non-static Z in the KV cache. A non-static Z is already
            # handled in the current code of the KV cache, but a static Z needs a different handling as its keys and values do not 
            # change across the consecutive steps of the autoregressive generation of a sampled sequence.

            if kv_cache.is_Z_static:
                if kv_cache.is_empty():
                    Z_dzXlz = Z
                    V_dmidXlz = V
                    #1. compute the Keys and Values for the Z sequence
                    K_hXdattnXlz = self.Wk_hXdattnXdz @ Z_dzXlz + self.bk_hXdattnX1
                    if V_dmidXlz is None:
                        V_hxdmidXlz = self.Wv_hXdmidXdz @ Z_dzXlz + self.bv_hXdmidX1
                    else:
                        V_hxdmidXlz = jnp.concatenate([V_dmidXlz[None, :, :] for _ in range(self.h)], axis=0)
    
                    #2. store them in the cache.
                    lz = K_hXdattnXlz.shape[-1]
                    for i in range(lz):
                        kv_cache.add(key=K_hXdattnXlz[:, :, i], value=V_hxdmidXlz[:, :, i])
            else:
                assert(Z.shape[1] == 1)
                Z_dzX1 = Z
                K_hXdattnX1 = self.Wk_hXdattnXdz @ Z_dzX1 + self.bk_hXdattnX1
                if V is None:
                    V_hxdmidX1 = self.Wv_hXdmidXdz @ Z_dzX1 + self.bv_hXdmidX1
                else:
                    assert(V.shape[1] == 1)
                    V_dmidX1 = V
                    V_hxdmidX1 = jnp.concatenate([V_dmidX1[None, :, :] for _ in range(self.h)], axis=0)
                #END_IF

                # let's also udpdate the kv cache
                kv_cache.add(key=K_hXdattnX1[:, :, 0], value=V_hxdmidX1[:, :, 0])
            #END_IF

            # get key and value tensors.
            K_hXdattnXlz, V_hxdmidXlz = kv_cache.get()

            # get key for the latest token
            assert(X.shape[1] == 1)
            X_dxX1 = X
            Q_hXdattnX1 = self.Wq_hXdattnXdx @ X_dxX1 + self.bq_hXdattnX1
            
            return Q_hXdattnX1, K_hXdattnXlz, V_hxdmidXlz, kv_cache
        #END_IF
        return


    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheMHA"] = None,\
    ) -> Sequence_t | tuple[Sequence_t, "KVCacheMHA"]:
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
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used.
            
            V:
                (optional) A :math:`d_out \times l_x` matrix containing the `value` sequence to be used.
                The columns denote the embedding vectors, and the sequence reads from
                left to right. This is more useful in training a retrival-augmented model, or, 
                when the value sequence is not necessarily constructable from the input primary and context
                sequences.
        
            kv_cache:
                KV cache for this multi-headed attention layer; used when running it in "inference" mode.

                `None` when running the attention in training mode; else `not None` when in inference mode.
            
        Returns:
            When `kv_cache is None`:
            :math:`d_out \times l_x` matrix containing the `value` sequence returned by applying the
            Multi-Headed Attention map.

            When `kv_cach is not None`:
            :math:`d_out \times 1` vector containing the `value` vector returned by applying the
            Multi-Headed Attention map onto the input X and Z sequences. And, the updated KV cache.
        """

        if kv_cache is None:
            K, Q, V, _ = self._get_QKV(X=X, Z=Z, V=V)
        else:
            K, Q, V, kv_cache = self._get_QKV(X=X, Z=Z, V=V, kv_cache=kv_cache)


        Q_hXdattnXlx = Q
        K_hXdattnXlz = K
        V_hxdmidXlz  = V

        S_hXlzXlx = jax.vmap(\
            lambda K_dattnXlz, Q_dattnXlx:\
                K_dattnXlz.T @ Q_dattnXlx,\
            in_axes=(0), out_axes=(0)\
        )(K_hXdattnXlz, Q_hXdattnXlx)

        S_hXlzXlx = jax.vmap(\
            lambda S_lzXlx:\
                Mask.apply(S_mXn=S_lzXlx),\
            in_axes=(0),\
            out_axes=(0),\
        )(S_hXlzXlx)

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
        Vtilda_doutXlx = self.Wo_doutXdk @ Y_dkXlx + self.bo_doutX1


        if kv_cache is None:
            return Vtilda_doutXlx
        else:
            return Vtilda_doutXlx, kv_cache

        return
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
        Mask = AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheMHA"] = None,\
    ):
        r"""Apply the Multi-Headed Self-Attention Map.

        See the docstring of MultiHeadedAttentionBase.__call__()

        ..note::
                
            Argument `Z` is no longer required as there is no separate context sequence.

        """
        return super().__call__(X=X, Z=X, Mask=Mask, V=V, kv_cache=kv_cache)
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
        Mask = AttentionMaskBase,\
        V : Optional[Sequence_t] = None,\
        kv_cache : Optional["KVCacheMHA"] = None,\
    ):
        r"""Apply the Multi-Headed Cross-Attention map.

        See the docstring of MultiHeadedAttentionBase.__call__().
        """
        return super().__call__(X=X, Z=Z, Mask=Mask, V=V, kv_cache=kv_cache)
##END_CLASS


#------------------------------------------------------

@partial(jax.tree_util.register_dataclass,
            data_fields=["buff_K_hXdattnXlz", "buff_V_hxdmidXlz", "curr_ptr"],
            meta_fields=['max_buffer_size', 'prealloc_cache', "is_Z_static", "h", "dattn", "dmid", "dtype"],
        )
@dataclasses.dataclass(frozen=True)
class KVCacheMHA(KVCache):
    r"""KV Cache for Multi-Headed Attention.
    """

    def __init__(self,\
        init_buffer_size : int,\
        max_buffer_size : int,\
        prealloc_cache : bool,\
        #---------**kwargs-----------------
        is_Z_static : bool,\
        h : int,\
        d_attn : int,\
        d_mid : int,\
        dtype : Any = jnp.float32,\
    ):
        r"""
        """

        assert(init_buffer_size <= max_buffer_size)

        self.max_buffer_size = max_buffer_size
        self.prealloc_cache = prealloc_cache
        self.is_Z_static = is_Z_static
        self.h = h
        self.dattn = d_attn
        self.dmid =d_mid
        self.dtype = dtype

        # allocate buffers for keys and values (K_hXdattnXlz, V_hxdmidXlz)
        if self.prealloc_cache:
            self.buff_K_hXdattnXlz = jnp.empty((self.h, self.dattn, self.max_buffer_size), dtype=self.dtype)
            self.buff_V_hxdmidXlz  = jnp.empty((self.h, self.dmid, self.max_buffer_size), dtype=self.dtype)
        else:
            self.buff_K_hXdattnXlz = jnp.empty((self.h, self.dattn, init_buffer_size), dtype=self.dtype)
            self.buff_V_hxdmidXlz  = jnp.empty((self.h, self.dmid, init_buffer_size), dtype=self.dtype)
        #END_IF

        # curr_ptr points to the location where a new entry to the cache is to be made in the buffers.
        self.curr_ptr = 0
        return

    def is_empty(self,) -> bool:
        return self.curr_ptr == 0

    def get(self, **kwargs) -> tuple[Tensor, Tensor]:
        r"""
        """
        assert(self.curr_ptr > 0)
        K = self.buff_K_hXdattnXlz[:, :, :(self.curr_ptr)]
        V = self.buff_V_hxdmidXlz[:, :, :(self.curr_ptr)]
        return K, V

    def add(self, key : Matrix, value : Matrix, **kwargs) -> "KVCacheMHA":
        r"""
        """
        key_hxdattn = key
        value_hxdmid = value

        buff_K_hXdattnXlz = self.buff_K_hXdattnXlz
        buff_V_hxdmidXlz = self.buff_V_hxdmidXlz

        if not self.prealloc_cache:
            # check if we need to grow the buffer allocation.
            if self.curr_ptr == self.buff_K_hXdattnXlz.shape[-1]\
                and self.buff_K_hXdattnXlz.shape[-1] < self.max_buffer_size:
                buff_K_hXdattnXlz = jnp.concatenate([\
                    buff_K_hXdattnXlz, jnp.zeros(shape=(self.h,self.dattn,1), dtype=self.dtype)\
                ], axis=-1)
                buff_V_hxdmidXlz = jnp.concatenate([\
                    buff_V_hxdmidXlz, jnp.zeros(shape=(self.h,self.dmid,1), dtype=self.dtype)\
                ], axis=-1)

        buff_K_hXdattnXlz = KVCacheMHA._update_buff(\
            buff=buff_K_hXdattnXlz,\
            curr_ptr=self.curr_ptr,\
            key_or_value=key_hxdattn,\
            max_len=self.max_buffer_size\
        )

        buff_V_hxdmidXlz = KVCacheMHA._update_buff(\
            buff=buff_V_hxdmidXlz,\
            curr_ptr=self.curr_ptr,\
            key_or_value=value_hxdmid,\
            max_len=self.max_buffer_size\
        )
        
        curr_ptr = jnp.where(\
            self.curr_ptr == self.max_buffer_size,\
            self.curr_ptr,\
            self.curr_ptr+1,\
        )
        return dc_replace(obj=self,\
                    buff_K_hXdattnXlz=buff_K_hXdattnXlz,\
                    buff_V_hxdmidXlz=buff_V_hxdmidXlz,\
                    curr_ptr=curr_ptr\
                )

    def reset(self, **kwargs) -> "KVCacheMHA":
        r"""
        """
        return dc_replace(obj=self, curr_ptr=0)

    @staticmethod
    def _update_buff(buff, curr_ptr, key_or_value, max_len):
        return jax.lax.cond(\
            curr_ptr == max_len,\
            lambda b: jnp.roll(a=b, shift=-1, axis=-1).at[:, :, -1].set(key_or_value),
            lambda b: b[:, :, curr_ptr].set(key_or_value),
            buff,\
        )
#END_CLASS