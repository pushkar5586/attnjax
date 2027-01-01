r"""Class encapsulating the Encoder-Decoder Transformer described
the `Algorithm 8` presented in the following paper:
    
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)

This transformer architecture is usually used in Sequence-to-sequence (see2seq) models.


.. figure:: /_static/edtransformer-architecture-light.svg
   :class: only-light
   :alt: Dataflow of the attnjax encoder-decoder transformer.
   :align: center

.. figure:: /_static/edtransformer-architecture-dark.svg
   :class: only-dark
   :alt: Dataflow of the attnjax encoder-decoder transformer.
   :align: center

   The ``EDTransformer`` forward pass, with the encoder and decoder blocks expanded.

"""

import jax
import jax.numpy as jnp
from flax import nnx

from dataclasses import dataclass, replace as dc_replace
from functools import partial

from ..core.mha import (\
    MultiHeadedSelfAttention,\
    MultiHeadedCrossAttention,\
)
from ..core.layer_norm import LayerNorm

from ..utils.loss_utils import masked_logprob_sum
from ..utils.checks import jaxassert
from typing import Optional, Any
from ..core.types import (\
    JAX_PRNG_KEY,\
    Array,\
    Matrix,\
    Sequence_t,\
    MatrixRowwiseSoftmax_t,\
    MatrixRowwiseLogSoftmax_t,\
    Zero,\
)
from ..core.tensorbuf import TensorBuf, alloc_tensor_buf
from ..core.kv_cache import KVCache
from ..core.mask import AttentionMaskBase

from ..utils.samplers import sample_tokens

default_param_init = jax.nn.initializers.lecun_normal()


@partial(jax.tree_util.register_dataclass,
            data_fields=['mhsa_kv_cache', 'mhca_kv_cache'],
            meta_fields=[],
        )
@dataclass(frozen=True)
class DecoderKVCache:
    mhsa_kv_cache : KVCache #batched kv cache
    mhca_kv_cache : KVCache #batched kv cache

    def reset_kv_cache(self,) -> "DecoderKVCache":
        return DecoderKVCache(\
            mhsa_kv_cache=self.mhsa_kv_cache.reset(),\
            mhca_kv_cache=self.mhca_kv_cache.reset(),\
        )
#END_CLASS


@partial(jax.tree_util.register_dataclass,
            data_fields=['decoder_kv_caches', 'Z_cache'],
            meta_fields=[],
        )
@dataclass(frozen=True)
class EDTransformerKVCache:
    decoder_kv_caches : DecoderKVCache # batches kv caches
    Z_cache : TensorBuf

    def reset_kv_cache(self,) -> "EDTransformerKVCache":
        return EDTransformerKVCache(\
            decoder_kv_caches=self.decoder_kv_caches.reset_kv_cache(),\
            Z_cache=self.Z_cache.reset(),\
        )
#END_CLASS



class Encoder(nnx.Module):
    r"""Class encapsulating the Encoder layer of the Encoder-Decoder Transformer described
    in steps 5-8 of the `Algorithm 8` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        h : int,\
        d_e : int,\
        d_mlp : int,\
        d_attn : int,\
        d_mid : int,\
        jax_prng_key : JAX_PRNG_KEY,\
        use_bias_q : Optional[bool] = False,\
        use_bias_k : Optional[bool] = False,\
        use_bias_v : Optional[bool] = False,\
        use_bias_o : Optional[bool] = False,\
        use_bias_mlp1 : Optional[bool] = False,\
        use_bias_mlp2 : Optional[bool] = False,\
        act_mlp1 : Optional[callable] = nnx.relu,\
        param_dtype : Optional[Any] =jnp.float32,\
        matrix_rowwise_softmax : Optional[MatrixRowwiseSoftmax_t] = partial(nnx.softmax, axis=-1),\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initialize the Encoder Block.

        Args:
            h:
                (int) number of heads in the multi-headed self-attention layer.
            d_e:
                (int) the dimension of token vectors in the context sequence (refered to by `Z`
                in the algorithm's description).
            d_mlp:
                (int) the dimension of the space in which the first MLP layer project their inputs and the 
                second mlp layer acts on.
            d_attn:
                (int) the dimenion of the key and the query vectors obtained from, respectively, the primary
                and the context sequences. This is is the dimension of the space in which the input token-vectors
                are projected and their similarity ascertained in each of the Attention heads.
            d_mid:
                (int) the dimension of the output token-vectors obtained from each of the Attention heads.
            jax_prng_key:
                (jax.Array) is a jax PRNG key, typically generated using `jax.random.key(<seed>)`.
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
                (bool) True if a bias term be used to obtain `output` vector obtained from the value vectors returned
                by each of the heads of the multi-headed self-attention layer; else, False.
                
            use_bias_mlp1:
                (bool) Self-explanatory.
            use_bias_mlp2:
                (bool) Self-explanatory.
            act_mlp1:
                (callable) the activation function used by MLP1.
            
            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters of the
                Multi-Headed Attention map.
            matrix_rowwise_softmax:
                A function that performs a softmax-style transformation along the ROWS of an input matrix A_nXm.
                
            param_init:
                An initializer function, used to initialize the learnable params of this Attention map with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """

        self.de = d_e
        self.dmlp = d_mlp
        self.use_bias_mlp1 = use_bias_mlp1
        self.use_bias_mlp2 = use_bias_mlp2
        self.param_dtype = param_dtype

        jprngkeys = jax.random.split(jax_prng_key, 5)

        self.mhsa = MultiHeadedSelfAttention(\
            h=h,\
            d_x=d_e, d_attn=d_attn, d_mid=d_mid,\
            d_out=d_e,\
            jax_prng_key=jprngkeys[0],\
            use_bias_q=use_bias_q, use_bias_k=use_bias_k, use_bias_v=use_bias_v, use_bias_o=use_bias_o,\
            param_dtype=param_dtype,\
            matrix_rowwise_softmax=matrix_rowwise_softmax,\
            param_init=param_init,\
        )

        self.layer_norm1 = LayerNorm(\
            d_e=d_e,\
            param_dtype=param_dtype,\
        )

        self.layer_norm2 = LayerNorm(\
            d_e=d_e,\
            param_dtype=param_dtype,\
        )

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))
        
        self.Wmlp1_dmlpXde = _init_params(jprngkeys[1], shape=(self.dmlp, self.de))
        self.bmlp1_dmlpX1  = _init_params(jprngkeys[2], shape=(self.dmlp,1)) if self.use_bias_mlp1\
                                else Zero(shape=(self.dmlp,1), dtype=param_dtype)
        self.act_mlp1      = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(jprngkeys[3], shape=(self.de, self.dmlp))
        self.bmlp2_deX1    = _init_params(jprngkeys[4], shape=(self.de,1)) if self.use_bias_mlp2\
                                else Zero(shape=(self.de,1), dtype=param_dtype)
        
        return

    def __call__(self,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
    ):
        r"""Run the Encoder block across a given sequence ``Z`` with Attention mask matrix ``Mask``.
        See the steps 5-8 in `Algorithm 8` of the afore-referred paper.

        Args:
            Z:
                A :math:`d_e \times l_z` matrix containing the sequence Z.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Mask:
                A :math:`l_z \times l_z` matrix denoting the ``Attention Mask`` to be used.
                Each element of the matrix is either 0 or 1.
        
        Returns:
            :math:`d_e \times l_z` matrix containing the result of applyng this Encoder block.
        """ 

        Z_deXlz = Z

        Z_deXlz = Z_deXlz + self.mhsa(X=Z_deXlz, Mask=Mask)
        Z_deXlz = jax.vmap(\
            lambda Z_de: self.layer_norm1(e=Z_de),\
            in_axes=(1), out_axes=(1)\
        )(Z_deXlz)
        Z_deXlz = Z_deXlz + self.Wmlp2_deXdmlp @ self.act_mlp1(\
            self.Wmlp1_dmlpXde @ Z_deXlz + self.bmlp1_dmlpX1\
        ) + self.bmlp2_deX1
        Z_deXlz = jax.vmap(\
            lambda Z_de: self.layer_norm2(e=Z_de),\
            in_axes=(1), out_axes=(1)\
        )(Z_deXlz)
        return Z_deXlz
##END_CLASS


class Decoder(nnx.Module):
    r"""Class encapsulating the Decoder layer of the Encoder-Decoder Transformer described
    in steps 14-19 of the `Algorithm 8` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        h_sa : int,\
        h_ca : int,\
        d_e : int,\
        d_mlp : int,\
        d_attn_sa : int,\
        d_attn_ca : int,\
        d_mid_sa : int,\
        d_mid_ca : int,\
        jax_prng_key : JAX_PRNG_KEY,\
        use_bias_q_sa=False, use_bias_k_sa=False, use_bias_v_sa=False, use_bias_o_sa=False,\
        use_bias_q_ca=False, use_bias_k_ca=False, use_bias_v_ca=False, use_bias_o_ca=False,\
        use_bias_mlp1=False, use_bias_mlp2=False,\
        act_mlp1 : callable = nnx.relu,\
        param_dtype=jnp.float32,\
        matrix_rowwise_softmax : MatrixRowwiseSoftmax_t = partial(nnx.softmax, axis=-1),\
        param_init = default_param_init,\
    ):
        r"""Initialize the Decoder Block.

        .. note::

            The suffix `_sa` refers to arguments that initialize the Multi-Headed Self-Attention block
            (in line 14 of the algorithm).

            The suffix `_ca` refers to arguments that initialize the Multi-Headed Cross-Attention block
            (in line 16 of the algorithm).
        
        
        Args:
            id:
                (int) A  unique integer id of this decoder block in the downstream transformer architecture.
            h_sa:
                (int) number of heads in the multi-headed self-attention layer.
            h_ca:
                (int) number of heads in the multi-headed cross-attention layer.
            d_e:
                (int) the dimension of token vectors in the context sequence (refered to by `Z`
                in the algorithm's description).
            d_mlp:
                (int) the dimension of the space in which the first MLP layer project their inputs and the 
                second mlp layer acts on.
            d_attn_sa:
                (int) the dimenion of the key and the query vectors used by the multi-headed self-attention layer
            d_attn_ca:
                (int) the dimenion of the key and the query vectors used by the multi-headed cross-attention layer
            d_mid_sa:
                (int) the dimension of the value token-vectors output by each head of the multi-headed self-attention layer.
            d_mid_ca:
                (int) the dimension of the value token-vectors output by each head of the multi-headed cross-attention layer.
            jax_prng_key:
                (jax.Array) a jax PRNG key, typically generated by `jax.random.key(<seed>)`.

            use_bias_q_sa:
                (bool) True if a bias term be used to obtain `query` vectors in the multi-headed self-attention layer; else, False.
            use_bias_k_sa:
                (bool) True if a bias term be used to obtain `key` vectors in the multi-headed self-attention layer; else, False.
            use_bias_v_sa:
                (bool) True if a bias term be used to obtain `value` vectors in the multi-headed self-attention layer; else, False.
            use_bias_o_sa:
                (bool) True if a bias term be used to obtain `output` vector obtained from the value vectors returned
                by each of the heads of the multi-headed self-attention layer; else, False.
                
            use_bias_q_ca:
                (bool) True if a bias term be used to obtain `query` vectors in the multi-headed cross-attention layer; else, False.
            use_bias_k_ca:
                (bool) True if a bias term be used to obtain `key` vectors in the multi-headed cross-attention layer; else, False.
            use_bias_v_ca:
                (bool) True if a bias term be used to obtain `value` vectors in the multi-headed cross-attention layer; else, False.
            use_bias_o_ca:
                (bool) True if a bias term be used to obtain `output` vector obtained from the value vectors returned
                by each of the heads of the multi-headed cross-attention layer; else, False.
                
            use_bias_mlp1:
                (bool) Self-explanatory.
            use_bias_mlp2:
                (bool) Self-explanatory.
            act_mlp1:
                (callable) the activation function used by MLP1.

            params_dtype:
                floating point datatype to use for representing all the variables and learnable parameters of the
                Multi-Headed Attention map.
            matrix_rowwise_softmax:
                A function that performs a softmax-style transformation along the ROWS of an input matrix A_nXm.
                
            param_init:
                An initializer function, used to initialize the learnable params of this Attention map with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """

        jprngkeys = jax.random.split(jax_prng_key, 6)

        self.mhsa = MultiHeadedSelfAttention(\
            h=h_sa,\
            d_x=d_e, d_attn=d_attn_sa, d_mid=d_mid_sa,\
            d_out=d_e,\
            jax_prng_key=jprngkeys[0],\
            use_bias_q=use_bias_q_sa,\
            use_bias_k=use_bias_k_sa,\
            use_bias_v=use_bias_v_sa,\
            use_bias_o=use_bias_o_sa,\
            param_dtype=param_dtype,\
            matrix_rowwise_softmax=matrix_rowwise_softmax,\
            param_init=param_init,\
        )

        self.layer_norm1 = LayerNorm(\
            d_e=d_e,\
            param_dtype=param_dtype,\
        )

        self.layer_norm2 = LayerNorm(\
            d_e=d_e,\
            param_dtype=param_dtype,\
        )

        self.layer_norm3 = LayerNorm(\
            d_e=d_e,\
            param_dtype=param_dtype,\
        )

        self.mhca = MultiHeadedCrossAttention(\
            h=h_ca,\
            d_x=d_e, d_z=d_e, d_attn=d_attn_ca, d_mid=d_mid_ca,\
            d_out=d_e,\
            jax_prng_key=jprngkeys[1],\
            use_bias_q=use_bias_q_ca,\
            use_bias_k=use_bias_k_ca,\
            use_bias_v=use_bias_v_ca,\
            use_bias_o=use_bias_o_ca,\
            param_dtype=param_dtype,\
            matrix_rowwise_softmax=matrix_rowwise_softmax,\
            param_init=param_init,\
        )

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))
        
        self.Wmlp1_dmlpXde = _init_params(jprngkeys[2], shape=(d_mlp, d_e))
        self.bmlp1_dmlpX1 = _init_params(jprngkeys[3], shape=(d_mlp,1)) if use_bias_mlp1\
                            else Zero(shape=(d_mlp,1), dtype=param_dtype)
        self.act_mlp1 = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(jprngkeys[4], shape=(d_e, d_mlp))
        self.bmlp2_deX1 = _init_params(jprngkeys[5], shape=(d_e,1)) if use_bias_mlp2\
                           else Zero(shape=(d_e,1), dtype=param_dtype)
        
        return


    def init_kv_cache(self, init_buffer_size : int, max_buffer_size : int, prealloc_cache : bool) -> DecoderKVCache:
        r"""Initialize the KV caches of all the attention blocks in this Decoder.
        """
        return DecoderKVCache(
            mhsa_kv_cache=self.mhsa.init_kv_cache(\
                init_buffer_size=init_buffer_size,\
                max_buffer_size=max_buffer_size,\
                prealloc_cache=prealloc_cache,\
                is_Z_static=False,\
                ),\
            mhca_kv_cache=self.mhca.init_kv_cache(\
                init_buffer_size=init_buffer_size,\
                max_buffer_size=max_buffer_size,\
                prealloc_cache=prealloc_cache,\
                is_Z_static=True,\
            ),\
        )

    @staticmethod
    def reset_kv_cache(kv_cache : DecoderKVCache) -> DecoderKVCache:
        return kv_cache.reset_kv_cache()
    

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask_sa : AttentionMaskBase,\
        Mask_ca : AttentionMaskBase,\
        kv_cache : Optional[DecoderKVCache] = None,\
    ) -> Sequence_t | tuple[Sequence_t, DecoderKVCache]:
        r"""Run the Decoder block across a given sequences ``X`` and ``Z`` with Attention
        mask matrices ``Mask_sa`` and ``Mask_ca``.

        See the steps 14-19 in `Algorithm 8` of the afore-referred paper.

        Args:
            X:
                A :math:`d_e \times l_x` matrix containing the sequence X.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            Z:
                A :math:`d_e \times l_z` matrix containing the sequence Z.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Mask_sa:
                A :math:`l_x \times l_x` matrix denoting the ``Attention Mask`` to be used by the 
                Multi-headed Self-Attention layer. Each element of the matrix is either 0 or 1.
            
            Mask_ca:
                A :math:`l_z \times l_x` matrix denoting the ``Attention Mask`` to be used by the 
                Multi-headed Cross-Attention layer. Each element of the matrix is either 0 or 1.

            kv_cache:
                KV cache for this decoder block; used when running it in "inference" mode.
        
        Returns:
            When `kv_cache is None`:
                :math:`d_e \times l_x` matrix containing the result of applying this Decoder block.
            
            When `kv_cache is not None`:
                :math:`d_e \times 1` , that is, the last column of the :math:`d_e \times l_x` 
                containing the result of applying this Decoder block.

                And, the updated kv_cache.
        """

        if kv_cache is None:
            # forward pass in the training model
            jaxassert(\
                jnp.logical_and(\
                    jnp.logical_not(Mask_sa.isin_infer_mode()),\
                    jnp.logical_not(Mask_ca.isin_infer_mode()),\
                )\
            )

            X_deXlx = X
            Z_deXlz = Z

            X_deXlx = X_deXlx + self.mhsa(X=X_deXlx, Mask=Mask_sa)
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm1(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            X_deXlx = X_deXlx + self.mhca(X=X_deXlx, Z=Z_deXlz, Mask=Mask_ca)
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm2(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            X_deXlx = X_deXlx + self.Wmlp2_deXdmlp @ self.act_mlp1(\
                self.Wmlp1_dmlpXde@X_deXlx + self.bmlp1_dmlpX1\
            ) + self.bmlp2_deX1
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm3(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            return X_deXlx

        else:
            #in infer mode.

            jaxassert(Mask_sa.isin_infer_mode())
            jaxassert(Mask_ca.isin_infer_mode())

            X_deX1 = X
            jaxassert(jnp.logical_and(len(X_deX1.shape) == 2, X_deX1.shape[1] == 1))

            Z_deXlz = Z
            V_deX1, mhsa_kv_cache = self.mhsa(X=X_deX1, Mask=Mask_sa, kv_cache=kv_cache.mhsa_kv_cache)
            X_deX1 = X_deX1 + V_deX1
            X_deX1 = self.layer_norm1(e=X_deX1[:,0])[:, None]
            V_deX1, mhca_kv_cache = self.mhca(X=X_deX1, Z=Z_deXlz, Mask=Mask_ca, kv_cache=kv_cache.mhca_kv_cache)
            X_deX1 = X_deX1 + V_deX1
            X_deX1 = self.layer_norm2(e=X_deX1[:,0])[:, None]
            X_deX1 = X_deX1 + self.Wmlp2_deXdmlp @ self.act_mlp1(\
                            self.Wmlp1_dmlpXde@X_deX1 + self.bmlp1_dmlpX1\
                        ) + self.bmlp2_deX1
            X_deX1 = self.layer_norm3(e=X_deX1[:,0])[:, None]
            return X_deX1, DecoderKVCache(mhsa_kv_cache=mhsa_kv_cache, mhca_kv_cache=mhca_kv_cache)
##END_CLASS


class EDTransformer(nnx.Module):
    r"""Class encapsulating the Encoder-Decoder Transformer described
    the `Algorithm 8` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        jax_prng_key : JAX_PRNG_KEY,\
        l_max : int,\
        N_v : int,\
        L_enc : int,\
        L_dec : int,\
        d_e : int, \
        #Encoder Layer Arguments:
        h_enc : int,\
        d_attn_enc : int,\
        d_mid_enc : int,\
        d_mlp_enc : int,\
        use_bias_q_enc : Optional[bool] = False,\
        use_bias_k_enc : Optional[bool] = False,\
        use_bias_v_enc : Optional[bool] = False,\
        use_bias_o_enc : Optional[bool] = False,\
        use_bias_mlp1_enc : Optional[bool] = False,\
        use_bias_mlp2_enc : Optional[bool] = False,\
        act_mlp1_enc : Optional[callable] = nnx.relu,\
        matrix_rowwise_softmax_enc : Optional[MatrixRowwiseSoftmax_t] = partial(nnx.softmax, axis=-1),\
        param_init_enc : Optional[callable] = default_param_init,\
        #Decoder Layer Arguments:
        h_sa_dec : int = 2,\
        h_ca_dec : int = 2,\
        d_attn_sa_dec : int = 10,\
        d_mid_sa_dec : int = 10,\
        d_attn_ca_dec : int = 10,\
        d_mid_ca_dec : int = 10,\
        d_mlp_dec : int = 2,\
        use_bias_q_sa_dec : Optional[bool] = False,\
        use_bias_k_sa_dec : Optional[bool] = False,\
        use_bias_v_sa_dec : Optional[bool] = False,\
        use_bias_o_sa_dec : Optional[bool] = False,\
        use_bias_q_ca_dec : Optional[bool] = False,\
        use_bias_k_ca_dec : Optional[bool] = False,\
        use_bias_v_ca_dec : Optional[bool] = False,\
        use_bias_o_ca_dec : Optional[bool] = False,\
        use_bias_mlp1_dec : Optional[bool] = False,\
        use_bias_mlp2_dec : Optional[bool] = False,\
        act_mlp1_dec : Optional[callable] = nnx.relu,\
        matrix_rowwise_softmax_dec : Optional[MatrixRowwiseSoftmax_t] = partial(nnx.softmax, axis=-1),\
        param_init_dec : Optional[callable] = default_param_init,\
        #Final Layer:
        matrix_rowwise_softmax_forprobs : Optional[MatrixRowwiseSoftmax_t] = partial(nnx.softmax, axis=-1),\
        matrix_rowwise_log_softmax_forprobs : Optional[MatrixRowwiseLogSoftmax_t] = partial(nnx.log_softmax, axis=-1),\
        #All other params:
        param_dtype : Optional[Any] = jnp.float32,\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initialize the EDTransformer. 
        Arguments are self-explanatory.
        """

        self.l_max = l_max
        self.de = d_e
        self.Nv = N_v
        self.param_dtype = param_dtype

        k1, k2, k3, k4 = jax.random.split(jax_prng_key, 4)

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))

        self.We_deXNv   = _init_params(k1, shape=(d_e, N_v))
        self.Wp_deXlmax = _init_params(k2, shape=(d_e, l_max))
        self.Wu_NvXde   = _init_params(k3, shape=(N_v, d_e)) ## is set to the transpose of We_deXNv by many.

        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_encoder(jax_prng_key):
            return Encoder(
                h=h_enc,\
                d_e=d_e,\
                d_mlp=d_mlp_enc,\
                d_attn=d_attn_enc,\
                d_mid=d_mid_enc,\
                jax_prng_key=jax_prng_key,\
                use_bias_q=use_bias_q_enc,\
                use_bias_k=use_bias_k_enc,\
                use_bias_v=use_bias_v_enc,\
                use_bias_o=use_bias_o_enc,\
                use_bias_mlp1=use_bias_mlp1_enc,\
                use_bias_mlp2=use_bias_mlp2_enc,\
                act_mlp1=act_mlp1_enc,\
                param_dtype=param_dtype,\
                matrix_rowwise_softmax=matrix_rowwise_softmax_enc,\
                param_init=param_init_enc,\
            )
        
        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_decoder(jax_prng_key):
            return Decoder(
                h_sa=h_sa_dec,\
                h_ca=h_ca_dec,\
                d_e=d_e,\
                d_mlp=d_mlp_dec,\
                d_attn_sa=d_attn_sa_dec,\
                d_attn_ca=d_attn_ca_dec,\
                d_mid_sa=d_mid_sa_dec,\
                d_mid_ca=d_mid_ca_dec,\
                jax_prng_key=jax_prng_key,\
                use_bias_q_sa=use_bias_q_sa_dec,\
                use_bias_k_sa=use_bias_k_sa_dec,\
                use_bias_v_sa=use_bias_v_sa_dec,\
                use_bias_o_sa=use_bias_o_sa_dec,\
                use_bias_q_ca=use_bias_q_ca_dec,\
                use_bias_k_ca=use_bias_k_ca_dec,\
                use_bias_v_ca=use_bias_v_ca_dec,\
                use_bias_o_ca=use_bias_o_ca_dec,\
                use_bias_mlp1=use_bias_mlp1_dec,\
                use_bias_mlp2=use_bias_mlp2_dec,\
                act_mlp1=act_mlp1_dec,\
                param_dtype=param_dtype,\
                matrix_rowwise_softmax=matrix_rowwise_softmax_dec,\
                param_init=param_init_dec,\
            )
            
        jprngkeys = jax.random.split(k4, L_enc + L_dec)
        self.encoder_blocks = create_encoder(jprngkeys[:L_enc])
        self.decoder_blocks = create_decoder(jprngkeys[L_enc:])

        self.matrix_rowwise_softmax_forprobs = matrix_rowwise_softmax_forprobs
        self.matrix_rowwise_log_softmax_forprobs = matrix_rowwise_log_softmax_forprobs
        return

    def init_kv_cache(self,\
        prompt_z_len : int,\
        init_buffer_size : int,\
        max_buffer_size : int,\
        prealloc_cache : bool,\
    ) -> EDTransformerKVCache:
        r"""Initialize the KV caches of all the encoder and decoder blocks in this transformer architecture.
        """

        @nnx.vmap(in_axes=(0), out_axes=(0))
        def init_decoder_kv_cache(decoder : Decoder):
            return decoder.init_kv_cache(\
                init_buffer_size=init_buffer_size,\
                max_buffer_size=max_buffer_size,\
                prealloc_cache=prealloc_cache,\
            )
        decoder_kv_caches = init_decoder_kv_cache(self.decoder_blocks)

        return EDTransformerKVCache(
            decoder_kv_caches=decoder_kv_caches,\
            Z_cache=alloc_tensor_buf(\
                shape=(self.de,),\
                init_len=prompt_z_len,\
                max_len=prompt_z_len,\
                prealloc=prealloc_cache,\
                dtype=self.param_dtype,\
            ),\
        )

    @staticmethod
    def reset_kv_cache(kv_cache : EDTransformerKVCache) -> EDTransformerKVCache:
        @nnx.vmap(in_axes=(0), out_axes=(0))
        def reset_decoder_kv_cache(kv_cache : DecoderKVCache):
            return kv_cache.reset_kv_cache()

        decoder_kv_caches = reset_decoder_kv_cache(kv_cache.decoder_kv_caches)
        return EDTransformerKVCache(\
            decoder_kv_caches=decoder_kv_caches,\
            Z_cache=kv_cache.Z_cache.reset(),\
        )
    

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None), out_axes=nnx.Carry)
    def encoder_fwd_pass(\
        encoder : Encoder,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
    ):
        Z = encoder(Z=Z, Mask=Mask)
        return Z

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None, None, None), out_axes=nnx.Carry)
    def decoder_fwd_pass(\
        decoder : Decoder,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask_sa : AttentionMaskBase,\
        Mask_ca: AttentionMaskBase,\
    ) -> Sequence_t:
        X = decoder(X=X, Z=Z, Mask_sa=Mask_sa, Mask_ca=Mask_ca)
        return X

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None, None, None, 0), out_axes=(nnx.Carry, 0))
    def decoder_fwd_pass_infer(\
        decoder : Decoder,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask_sa : AttentionMaskBase,\
        Mask_ca: AttentionMaskBase,\
        kv_cache : DecoderKVCache,\
    ) -> tuple[Sequence_t, DecoderKVCache]:
        X, kv_cache = decoder(X=X, Z=Z, Mask_sa=Mask_sa, Mask_ca=Mask_ca, kv_cache=kv_cache)
        return X, kv_cache
    

    def __call__(self,\
        x_tokids : Array,\
        z_tokids : Array,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        kv_cache : Optional[EDTransformerKVCache] = None,\
        curr_seqlen : int = None,\
        log_probs : Optional[bool] = False,\
    ):
        return self.forward(\
            x_tokids=x_tokids,\
            z_tokids=z_tokids,\
            Mask_enc=Mask_enc,\
            Mask_dec_sa=Mask_dec_sa,\
            Mask_dec_ca=Mask_dec_ca,\
            kv_cache=kv_cache,\
            curr_seqlen=curr_seqlen,\
            log_probs=log_probs,\
        )


    def _get_Z_enc(self,\
        z_tokids : Array,\
        Mask_enc : AttentionMaskBase,\
    ):
        lz = z_tokids.shape[0]
        Z_lzxde = jax.vmap(\
            lambda z, t:\
                self.We_deXNv[:, z] + self.Wp_deXlmax[:, t],\
            in_axes=(0), out_axes=(0)\
        )(z_tokids, jnp.arange(lz))
        Z_deXlz = Z_lzxde.T
        Z_deXlz = EDTransformer.encoder_fwd_pass(\
            encoder=self.encoder_blocks,
            Z=Z_deXlz,\
            Mask=Mask_enc\
        )
        return Z_deXlz

    def forward(self,\
        x_tokids : Array,\
        z_tokids : Array,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        kv_cache : Optional[EDTransformerKVCache] = None,\
        curr_seqlen : int = None,\
        log_probs : Optional[bool] = False,\
    ) -> Matrix | tuple[Array, EDTransformerKVCache]:
        r"""Forward pass of the EDTransformer as described in steps 1-21 of ``Algorithm 8``
        presented in the following paper:

            Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
            (https://arxiv.org/pdf/2207.09238)

        Args:
            x_tokids:
                (jax.Array) The primary sequence: an array of shape (lx,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `x`).

                .. note::
                    Note that if "x" is an actual/real sequence, it is first tokenized
                    into a sequence of tokens (say, "x_toks"). Each of the tokens in "x_toks" is replaced by 
                    its unique id :math:`\in \mathbb{N}` -- referred to as "x_tokids"; which is then
                    fed as an argument to this transformer.
            
            z_tokids:
                (jax.Array) The context sequence: an array of shape (lz,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `z`).
            
            Mask_enc:
                Attention Mask to be used in the Multi-Headed Self-Attention layer in the Encoder blocks.
            
            Mask_dec_sa:
                Attention Mask to be used in the Multi-Headed Self-Attention layer in the Decoder blocks.
            
            Mask_dec_ca:
                Attention Mask to be used in the Multi-Headed Cross-Attention layer in the Decoder blocks.

            kv_cache:
                KV cache that helps speed-up the inference from this transformer model. 
                If set to `None`, we are in training model, else in inference mode.

            log_probs:
                (bool) When False (the default), P is returned as probabilities. When True, the
                natural logarithm of P is returned instead, via a log-softmax, so that a probability
                which underflows to 0 in `param_dtype` yields a large finite log-probability rather
                than `-inf`. Used by `EDTransformer.train`.

        Returns:
            When `kv_cache is None`:
                A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing the 
                conditional probabilities derived from the primary and context sequences, with the
                t-th column having the following interpretation:

                .. math::
                    
                    P[:, t] = P_{\theta}(x[t+1] | x[1:t], z) \in (0,1)^{Nv}

                where "x" is "x_tokids" and "z" is "z_tokids"; and :math:`\theta` denotes
                all the learnable parameters of this EDTransformer model.
            
            When When `kv_cache is not None`:
                1) A vector P of length :math:`Nv` representing token probabilities:

                .. math::
                    
                    P[:] = P_{\theta}(x[t+1] | x[1:t], z) \in (0,1)^{Nv}

                where "x" is "x_tokids" and "z" is the "z_tokids, and :math:`\theta` denotes
                all the (possibly already learnt) parameters of this EDTransformer model.

                2) the updated kv_cache.
        """

        if kv_cache is None:

            # forward pass in the training model
            jaxassert(\
                jnp.logical_and(\
                    jnp.logical_not(Mask_dec_sa.isin_infer_mode()),\
                    jnp.logical_not(Mask_dec_ca.isin_infer_mode()),\
                )\
            )

            Z_deXlz = self._get_Z_enc(z_tokids=z_tokids, Mask_enc=Mask_enc)

            lx = x_tokids.shape[0]
            X_lxXde = jax.vmap(\
                lambda x, t: self.We_deXNv[:, x] + self.Wp_deXlmax[:, t],\
                in_axes=(0), out_axes=(0)\
            )(x_tokids, jnp.arange(lx))
            X_deXlx = X_lxXde.T
            X_deXlx = EDTransformer.decoder_fwd_pass(\
                decoder=self.decoder_blocks,\
                X=X_deXlx, Z=Z_deXlz,\
                Mask_sa=Mask_dec_sa, Mask_ca=Mask_dec_ca\
            )

            rowwise_forprobs = self.matrix_rowwise_log_softmax_forprobs if log_probs\
                else self.matrix_rowwise_softmax_forprobs
            P_NvXlx = rowwise_forprobs((self.Wu_NvXde @ X_deXlx).T).T
            return P_NvXlx
        else:
            #in infer mode.
            jaxassert(\
                jnp.logical_and(\
                    jnp.logical_and(\
                        Mask_enc.isin_infer_mode(),\
                        Mask_dec_sa.isin_infer_mode(),\
                    ),\
                    Mask_dec_ca.isin_infer_mode()
                )
            )
            jaxassert( jnp.logical_not(kv_cache.Z_cache.is_empty()))

            Z_cache = kv_cache.Z_cache
            (Z_deXlz, Z_cptr) = Z_cache.get()
            jaxassert(Z_deXlz.shape[1] == Z_cache.max_len)

            x_last = x_tokids[-1]
            x_de = self.We_deXNv[:, x_last] + self.Wp_deXlmax[:, curr_seqlen]
            X_deX1, decoder_kv_caches = EDTransformer.decoder_fwd_pass_infer(\
                decoder=self.decoder_blocks,\
                X=x_de[:, None], Z=Z_deXlz,\
                Mask_sa=Mask_dec_sa, Mask_ca=Mask_dec_ca,\
                kv_cache=kv_cache.decoder_kv_caches,
            )
            P_NvX1 = self.matrix_rowwise_softmax_forprobs((self.Wu_NvXde @ X_deX1).T).T
            p_Nv = P_NvX1[:, 0]
            return p_Nv, EDTransformerKVCache(decoder_kv_caches=decoder_kv_caches, Z_cache=Z_cache)
        

    @staticmethod
    def infer(\
        transformer : "EDTransformer",\
        jax_prng_key : JAX_PRNG_KEY,\
        prompt_z_tokids : jax.Array,\
        l_gen_max : int,\
        bos_token_id : int,\
        eos_token_id : int,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        tau : float = 1.,\
        _test_infer_impl : Optional[bool] = False,\
        _test_x_tokids : Optional[Array] = None,\
    ) -> Sequence_t | tuple[Sequence_t, ...]:
        r"""Prompting a trained model and using it to generate another sequence.

        Implementation of the `Algorithm 15` presented in the following paper:
        
            Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
            (https://arxiv.org/pdf/2207.09238)
        
        Args:
            jax_prng_key:
                (jax.Array) jax PRNG key used for random sampling step in the autoregressive generation.

            z_tokids:
                (jax.Array) The prompt sequence: an array of shape (lz,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `z`).

                .. note::
                    Note that if "z" is an actual/real sequence, it is first tokenized
                    into a sequence of tokens (say, "z_toks"). Each of the tokens in "z_toks" is replaced by 
                    its unique id :math:`\in \mathbb{N}` -- referred to as "z_tokids"; which is then
                    fed as an argument to this transformer.
            
            l_gen_max:
                (int) the maximum allowable length of the generated sequence.

            bos_token_id:
                (int) an integer denoting the token of `bos_token` (i.e., the beginning-of-sentence) used
                while training this transformer model.
            
            eos_token_id:
                (int) an integer denoting the token of `eos_token` (i.e., the end-of-sentence) used
                while training this transformer model.
            
            Mask_enc:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Encoder blocks.
            
            Mask_dec_sa:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Decoder blocks.
            
            Mask_dec_ca:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Cross-Attention
                layer in the Decoder blocks.

            tau:
                (float) temperature paramter :math:`\in (0, \infty)`.

                tau = 1 => faithful sampling.
                tau = jnp.inf => uniform sampling.

            kv_cache:
                KVCache to be used during inference. A value of `None` implies that 
                the KVCache should be allocated inside the call to this function.

            prealloc_cache:
                (bool) is `kv_cache` is not already initialized, we will have to init it inside this function.
                When `prealloc_cache` is = True, we init the kv caches by preallocating maximum memory they will
                need to hold all the keys and values in them. This typically means they will hold "max_context_length"
                number of keys and values. Note that "prealloc_cache" = True in case the inference is done inside a 
                jit-compiled codepath, which could be the case if we are sampling multiple responses for a given prompt 
                (such as in the case in RL-based model generation).
            
        Returns:
            The autoregressively sampled sequence for the input prompt `z_tokids`, along with
            any other bookkeeping information.
        """

        #in infer mode.
        jaxassert(\
            jnp.logical_and(\
                jnp.logical_and(\
                    Mask_enc.isin_infer_mode(),\
                    Mask_dec_sa.isin_infer_mode(),\
                ),\
                Mask_dec_ca.isin_infer_mode()
            )
        )

        if _test_infer_impl: jaxassert( _test_x_tokids is not None )

        
        # First, initialize and populate the KV caches with the Keys and Values of the prompt sequence.
        kv_cache = transformer.init_kv_cache(\
            prompt_z_len=len(prompt_z_tokids),\
            init_buffer_size=l_gen_max,\
            max_buffer_size=l_gen_max,\
            prealloc_cache=True,\
        )
        # populate Z cache:
        Z_deXlz = transformer._get_Z_enc(\
            z_tokids=prompt_z_tokids,\
            Mask_enc=Mask_enc.set_infer_mode(False),\
        )
        kv_cache = dc_replace(\
            kv_cache,\
            Z_cache=kv_cache.Z_cache.add_batch(values=Z_deXlz),\
        )
        #populate decoder caches:
        prompt_x_tokids = jnp.array([bos_token_id])
        last_p_Nv, kv_cache = transformer.forward(\
            x_tokids=prompt_x_tokids,\
            z_tokids=prompt_z_tokids,\
            Mask_enc=Mask_enc,\
            Mask_dec_sa=Mask_dec_sa,\
            Mask_dec_ca=Mask_dec_ca,\
            kv_cache=kv_cache,\
            curr_seqlen=0,\
        )

        #
        # Second, we generate a new sequence:
        #
        def body_fn(inp : tuple[EDTransformer, ...]):
            (\
                transformer,\
                jax_prng_key,\
                Mask_enc, Mask_dec_sa, Mask_dec_ca,\
                p_N,\
                kv_cache,\
                prompt_z_tokids,\
                curr_x_tokids, curr_write_index, n_writes,\
                _test_x_tokids, _i, _P_NvxL,\
            ) = inp

            # sample from current P[]
            q_N = jnp.where(jnp.isinf(tau),\
                        jnp.full_like(p_N, 1./p_N.shape[0]),\
                        jnp.power(p_N, 1./tau)\
                    )
            k = jax.random.fold_in(key=jax_prng_key, data=n_writes)
            if not _test_infer_impl:
                sampled_tok = sample_tokens(jax_prng_key=k, p_N=q_N, n=1)
            else:
                sampled_tok = jnp.array([_test_x_tokids[_i]])

            # update the preallocated buffer with the sampled token
            curr_x_tokids = curr_x_tokids.at[curr_write_index].set(sampled_tok[0])
            
            # update the probs.
            p_N, kv_cache\
                = transformer.forward(\
                    x_tokids=sampled_tok,\
                    z_tokids=prompt_z_tokids,\
                    Mask_enc=Mask_enc,\
                    Mask_dec_sa=Mask_dec_sa,\
                    Mask_dec_ca=Mask_dec_ca,\
                    kv_cache=kv_cache,\
                    curr_seqlen=curr_write_index,\
                )

            if _test_infer_impl:
                _P_NvxL = _P_NvxL.at[:, _i].set(p_N)
            
            return (\
                transformer,\
                jax_prng_key,\
                Mask_enc, Mask_dec_sa, Mask_dec_ca,\
                p_N,\
                kv_cache,\
                prompt_z_tokids,\
                curr_x_tokids, curr_write_index+1, n_writes+1,\
                _test_x_tokids, _i+1, _P_NvxL,\
            )
        
        def cond_fn(inp):
            (\
                transformer,\
                jax_prng_key,\
                Mask_enc, Mask_dec_sa, Mask_dec_ca,\
                p_N,\
                kv_cache,\
                prompt_z_tokids,\
                curr_x_tokids, curr_write_index, n_writes,\
                _test_x_tokids, _i, _P_NvxL,\
            ) = inp
            if not _test_infer_impl:
                return jnp.logical_and(\
                    n_writes < l_gen_max,\
                    curr_x_tokids[curr_write_index-1] != eos_token_id,\
                )
            else:
                return _i < len(_test_x_tokids)


        curr_x_toks = jnp.concatenate([\
            prompt_x_tokids,\
            jnp.zeros(shape=(l_gen_max,), dtype=prompt_x_tokids.dtype),\
        ], axis=0)
        start_write_index = len(prompt_x_tokids)
        n_writes = 0

        if _test_infer_impl:
            _P_NvxL = jnp.zeros(shape=(transformer.Nv, l_gen_max))
        else:
            _P_NvxL = None
        
        init_val = (\
            transformer,\
            jax_prng_key,\
            Mask_enc, Mask_dec_sa, Mask_dec_ca,\
            last_p_Nv,\
            kv_cache,\
            prompt_z_tokids,\
            curr_x_toks, start_write_index, n_writes,\
            _test_x_tokids, 0, _P_NvxL,\
        )
        if True:
            final_val = nnx.while_loop(cond_fun=cond_fn, body_fun=body_fn, init_val=init_val)
        else:
            final_val = init_val
            while cond_fn(final_val):
                final_val = body_fn(final_val)

        (\
            _, _, _, _, _, last_p_Nv, kv_cache, _,\
            curr_x_toks, final_write_index, n_writes,\
            _test_x_tokids, _i, _P_NvxL,\
            ) = final_val

        if _test_infer_impl:
            infer_P_NvxL = _P_NvxL[:, :_i]
            _test_x_tokids_input = jnp.concatenate([prompt_x_tokids, _test_x_tokids], axis=0)
            fwd_P_NvXLlong = transformer.forward(\
                x_tokids=_test_x_tokids_input,\
                z_tokids=prompt_z_tokids,\
                Mask_enc=Mask_enc.set_infer_mode(False),\
                Mask_dec_sa=Mask_dec_sa.set_infer_mode(False),\
                Mask_dec_ca=Mask_dec_ca.set_infer_mode(False),\
            )

            fwd_P_NvXL = fwd_P_NvXLlong[:, len(prompt_x_tokids):]
            allclose = jnp.allclose(infer_P_NvxL, fwd_P_NvXL)
            print("\n--->> ALLCLOSE: ", allclose, "\n")
            if not allclose:
                print("\n\n INFER vs FWD match failed. Showing limited preview of the probabilities ->")
                print("infer_P_NvxL.shape, fwd_P_NvXL.shape -> ", infer_P_NvxL.shape, fwd_P_NvXL.shape)
                print('\n INFER:')
                print(infer_P_NvxL[:5])
                print('\n FWD:')
                print(fwd_P_NvXL[:5])
        #END_IF


        start = start_write_index
        end = final_write_index
        output_seq = curr_x_toks.at[start:end].get()
        #return curr_x_toks, start, end
        return output_seq


    @staticmethod
    def train(\
        model : "EDTransformer",\
        optimizer : "nnx.Optimizer",\
        x_tokids_Nxlx : Matrix,\
        z_tokids_Nxlz : Matrix,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        n_epochs : int = 1000,\
    ) -> tuple["EDTransformer", Any]:
        r"""Implementation of the canonical EDTraining ``Algorithm 11``
        presented in the following paper:

            Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
            (https://arxiv.org/pdf/2207.09238)


        Let the training data be represented as follows: :math:`(x_{1:N_{data}}, z_{1:N_{data}})`.

        Args:
            model:
                (nnx.Module) A transformer model of type implemented by this EDTransformer class.
            
            optimizer:
                (nnx.Optimizer) An nnx.Optimizer to train the model.
            
            x_tokids_Nxlx:
                (jax.Array/Matrix) a Matrix with i-th row (:math:`i \in {1, ..., N}`) denotes the primary sequence
                from the i-th pair from the training data: :math:`(x_{1:N_{data}}, z_{1:N_{data}})`.

                We denote the i-th pair's context sequence by `x_tokids` -- a vector of shape (lx,).

                Here: ``x_tokids`` is the primary sequence: an array of shape (lx,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `x`).

                .. note::
                    Note that if "x" is an actual/real sequence, it is first tokenized
                    into a sequence of tokens (say, "x_toks"). Each of the tokens in "x_toks" is replaced by 
                    its unique id :math:`\in \mathbb{N}` -- referred to as "x_tokids"; which is then
                    fed as an argument to this transformer.
            
            z_tokids_Nxlz:
                (jax.Array/Matrix) a Matrix with i-th row (:math:`i \in {1, ..., N}`) denotes the context sequence
                from the i-th pair from the training data: :math:`(x_{1:N_{data}}, z_{1:N_{data}})`. 
                
                We denote the i-th pair's context sequence by `z_tokids` -- a vector of shape (lz,).
                
                Here: ``z_tokids`` is the context sequence: an array of shape (lz,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `z`).

            Mask_enc:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Encoder blocks.
            
            Mask_dec_sa:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Decoder blocks.
            
            Mask_dec_ca:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Cross-Attention
                layer in the Decoder blocks.
            
            n_epochs:
                (int) the number of epochs (see Algorithm 11).

        Returns:
            (tuple) the input model but with updated parameters along with any other info of interest (such as training loss, etc.)
        """

        lx = x_tokids_Nxlx.shape[1]
        lz = z_tokids_Nxlz.shape[1]

        def loss_to_minimize(\
            model : "EDTransformer",\
            x_tokids_lx : Array,\
            z_tokids_lz : Array,\
            Mask_enc : AttentionMaskBase,\
            Mask_dec_sa : AttentionMaskBase,\
            Mask_dec_ca : AttentionMaskBase,\
        ) -> float:
            logP_NvXlx = model.forward(\
                x_tokids=x_tokids_lx,\
                z_tokids=z_tokids_lz,\
                Mask_enc=Mask_enc,\
                Mask_dec_sa=Mask_dec_sa,\
                Mask_dec_ca=Mask_dec_ca,\
                log_probs=True,\
            )
            ## next-token prediction: column t predicts token t+1, so drop the last column
            ## and the first target.
            loglikelihood = masked_logprob_sum(\
                logP_CXl=logP_NvXlx[:, :-1],\
                targets_l=x_tokids_lx[1:],\
            )
            return -loglikelihood

        val_and_grad_fn = nnx.value_and_grad(loss_to_minimize, argnums=0, has_aux=False)

        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def process_data(\
            carry : tuple["EDTransformer", nnx.Optimizer, tuple[AttentionMaskBase, ...]],\
            inp : tuple[Array, Array],\
        ) -> tuple[tuple["EDTransformer", nnx.Optimizer], Any]:
            model, optimizer, attn_masks = carry
            x_tokids_lx, z_tokids_lz = inp
            loss, grads = val_and_grad_fn(model, x_tokids_lx, z_tokids_lz, *attn_masks)
            optimizer.update(model, grads)
            return (model, optimizer, attn_masks), loss

        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
        def process_epoch(\
            carry : tuple["EDTransformer", nnx.Optimizer, Matrix, Matrix, tuple[AttentionMaskBase, ...]],\
            inp : int,\
        ) -> tuple[tuple["EDTransformer", nnx.Optimizer, Matrix, Matrix], Any]:
            model, optimizer, x_tokids_Nxlx, z_tokids_Nxlz, attn_masks = carry
            (model, optimizer, _), losses_nData \
                = process_data(\
                    carry=(model, optimizer, attn_masks),\
                    inp=(x_tokids_Nxlx, z_tokids_Nxlz),\
                )
            return (model, optimizer, x_tokids_Nxlx, z_tokids_Nxlz, attn_masks), losses_nData

        attn_masks = (Mask_enc, Mask_dec_sa, Mask_dec_ca)
        init_data = (model, optimizer, x_tokids_Nxlx, z_tokids_Nxlz, attn_masks)
        (final_model, *_), losses_nEpochsXnData = process_epoch(carry=init_data, inp=jnp.arange(n_epochs))
        return final_model, losses_nEpochsXnData
##END_CLASS