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

from functools import partial

from ..core.mha import (\
    MultiHeadedSelfAttention,\
    MultiHeadedCrossAttention,\
)
from ..core.layer_norm import LayerNorm

from typing import Optional, Any
from ..core.types import (\
    JAX_PRNG_KEY,\
    Vector,\
    Matrix,\
    Sequence_t,\
    MatrixSoftmax_t,\
    Zero,\
)
from ..core.tensorbuf import TensorBuf, alloc_tensor_buf
from ..core.kv_cache import KVCache
from ..core.mask import AttentionMaskBase

from ..utils.samplers import sample_tokens

default_param_init = jax.nn.initializers.lecun_normal()


DecoderKVCache = dict[int, KVCache]
EDTransformerKVCache = dict[int : str, DecoderKVCache | TensorBuf]


class _Encoder(nnx.Module):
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
        matrix_softmax : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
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
            matrix_softmax:
                A function that performs a softmax-style transformation on an input matrix A_nXm, as is defined as:

                .. math::
                    
                    \text{softmax}(A)[i, j] := \frac{\exp(A[i, j])}{\sum_k \exp(A[k, j])}
                
            param_init:
                An initializer function, used to initialize the learnable params of this Attention map with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """

        self.de = d_e
        self.dmlp = d_mlp
        self.use_bias_mlp1 = use_bias_mlp1
        self.use_bias_mlp2 = use_bias_mlp2

        jprngkeys = jax.random.split(jax_prng_key, 5)

        self.mhsa = MultiHeadedSelfAttention(\
            h=h,\
            d_x=d_e, d_attn=d_attn, d_mid=d_mid,\
            d_out=d_e,\
            jax_prng_key=jprngkeys[0],\
            use_bias_q=use_bias_q, use_bias_k=use_bias_k, use_bias_v=use_bias_v, use_bias_o=use_bias_o,\
            param_dtype=param_dtype,\
            matrix_softmax=matrix_softmax,\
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
        self.bmlp1_dmlp    = _init_params(jprngkeys[2], shape=(self.dmlp,1)) if self.use_bias_mlp1\
                                else Zero(shape=(self.dmlp,1), dtype=param_dtype)
        self.act_mlp1      = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(jprngkeys[3], shape=(self.de, self.dmlp))
        self.bmlp2_de      = _init_params(jprngkeys[4], shape=(self.de,1)) if self.use_bias_mlp2\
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
            self.Wmlp1_dmlpXde @ Z_deXlz + self.bmlp1_dmlp\
        ) + self.bmlp2_de
        Z_deXlz = jax.vmap(\
            lambda Z_de: self.layer_norm2(e=Z_de),\
            in_axes=(1), out_axes=(1)\
        )(Z_deXlz)
        return Z_deXlz
##END_CLASS


class _Decoder(nnx.Module):
    r"""Class encapsulating the Decoder layer of the Encoder-Decoder Transformer described
    in steps 14-19 of the `Algorithm 8` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        id : int,\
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
        matrix_softmax : MatrixSoftmax_t = partial(nnx.softmax, axis=0),\
        param_init = default_param_init,\
    ):
        r"""Initialize the Decoder Block.

        ..note::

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
            matrix_softmax:
                A function that performs a softmax-style transformation on an input matrix A_nXm, as is defined as:

                .. math::
                    
                    \text{softmax}(A)[i, j] := \frac{\exp(A[i, j])}{\sum_k \exp(A[k, j])}
                
            param_init:
                An initializer function, used to initialize the learnable params of this Attention map with 
                random floats. Refer to the documentation of the ``default_param_init`` for using other
                initializers from ``jax.nn.initializers`` library or to write your custom one.
        """

        self._id = id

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
            matrix_softmax=matrix_softmax,\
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
            matrix_softmax=matrix_softmax,\
            param_init=param_init,\
        )

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))
        
        self.Wmlp1_dmlpXde = _init_params(jprngkeys[2], shape=(d_mlp, d_e))
        self.bmlp1_dmlp = _init_params(jprngkeys[3], shape=(d_mlp,1)) if use_bias_mlp1\
                            else Zero(shape=(d_mlp,1), dtype=param_dtype)
        self.act_mlp1 = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(jprngkeys[4], shape=(d_e, d_mlp))
        self.bmlp2_de = _init_params(jprngkeys[5], shape=(d_e,1)) if use_bias_mlp2\
                           else Zero(shape=(d_e,1), dtype=param_dtype)
        
        return


    def init_kv_cache(self, init_buffer_size : int, max_buffer_size : int, prealloc_cache : bool) -> DecoderKVCache:
        r"""Initialize the KV caches of all the decoder blocks in this transformer architecture.

        Return a map from decoder_id to KVCache where decoder_id is the unique integer identifier
        of each decoder block.
        """
        return {\
            0 : self.mhsa.init_kv_cache(\
                    init_buffer_size=init_buffer_size,\
                    max_buffer_size=max_buffer_size,\
                    prealloc_cache=prealloc_cache,\
                    is_Z_static=False,\
                ),\
            1 : self.mhca.init_kv_cache(\
                    init_buffer_size=init_buffer_size,\
                    max_buffer_size=max_buffer_size,\
                    prealloc_cache=prealloc_cache,\
                    is_Z_static=True,\
                ),\
        }

    @staticmethod
    def reset_kv_cache(kv_cache : DecoderKVCache) -> DecoderKVCache:
        for k in kv_cache.keys():
            kv_cache[k] = kv_cache[k].reset_kv_cache()
        return kv_cache

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask_sa : AttentionMaskBase,\
        Mask_ca : AttentionMaskBase,\
        kv_cache : Optional[DecoderKVCache] = None,\
    ):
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
                It is a map from an interger to KVCache, where the integer is the unique integer
                id of the constituent Attention/Multi-Headed Attention blocks.
        
        Returns:
            When `kv_cache is None`:
                :math:`d_e \times l_x` matrix containing the result of applying this Decoder block.
            
            When `kv_cache is not None`:
                :math:`d_e \times 1` , that is, the last column of the :math:`d_e \times l_x` 
                containing the result of applying this Decoder block.

                And, the updated kv_cache.
        """

        if kv_cache is None:
            X_deXlx = X
            Z_deXlz = Z
            Mask_lxXlx = Mask_sa
            Mask_lzXlx = Mask_ca

            X_deXlx = X_deXlx + self.mhsa(X=X_deXlx, Mask=Mask_lxXlx)
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm1(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            X_deXlx = X_deXlx + self.mhca(X=X_deXlx, Z=Z_deXlz, Mask=Mask_lzXlx)
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm2(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            X_deXlx = X_deXlx + self.Wmlp2_deXdmlp @ self.act_mlp1(\
                self.Wmlp1_dmlpXde@X_deXlx + self.bmlp1_dmlp\
            ) + self.bmlp2_de
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm3(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            return X_deXlx

        else:
            #in infer mode.

            assert(Mask_sa.isin_infer_mode())
            assert(Mask_ca.isin_infer_mode())

            X_deX1 = X
            Z_deXlz = Z

            #get current kv-cache for mhsa
            mhsa_kv_cache = kv_cache[0]
            V_deX1, mhsa_kv_cache = self.mhsa(X=X_deX1, Mask=Mask_sa, kv_cache=mhsa_kv_cache)
            #update kv-cache for mhsa
            kv_cache[0] = mhsa_kv_cache

            X_deX1 = X_deX1 + V_deX1            

            X_deX1 = self.layer_norm1(e=X_deX1[:,0])[:, None]

            #get current kv-cache for mhca
            mhca_kv_cache = kv_cache[1]
            V_deX1, mhca_kv_cache = self.mhca(X=X_deX1, Z=Z_deXlz, Mask=Mask_ca, kv_cache=mhca_kv_cache)
            #update kv-cache for mhca
            kv_cache[1] = mhca_kv_cache

            X_deX1 = X_deX1 + V_deX1

            X_deX1 = self.layer_norm2(e=X_deX1[:,0])[:, None]
            X_deX1 = X_deX1 + self.Wmlp2_deXdmlp @ self.act_mlp1(\
                            self.Wmlp1_dmlpXde@X_deX1 + self.bmlp1_dmlp\
                        ) + self.bmlp2_de
            X_deX1 = self.layer_norm3(e=X_deX1[:,0])[:, None]
            return X_deX1, kv_cache


    def get_id(self,) -> int:
        return self._id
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
        matrix_softmax_enc : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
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
        matrix_softmax_dec : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init_dec : Optional[callable] = default_param_init,\
        #Final Layer:
        matrix_softmax_f : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        #All other params:
        param_dtype : Optional[Any] = jnp.float32,\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initialize the EDTransformer. 
        Arguments are self-explanatory.
        """

        self.l_max = l_max
        self.de = d_e
        self.param_dtype = param_dtype

        k1, k2, k3, k4 = jax.random.split(jax_prng_key, 4)

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))

        self.We_deXNv   = _init_params(k1, shape=(d_e, N_v))
        self.Wp_deXlmax = _init_params(k2, shape=(d_e, l_max))
        self.Wu_NvXde   = _init_params(k3, shape=(N_v, d_e)) ## is set to the transpose of We_deXNv by many.

        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_encoder(jax_prng_key, encoder_id):
            return _Encoder(
                id=encoder_id,\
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
                matrix_softmax=matrix_softmax_enc,\
                param_init=param_init_enc,\
            )
        
        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_decoder(jax_prng_key, decoder_id):
            return _Decoder(
                id=decoder_id,\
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
                matrix_softmax=matrix_softmax_dec,\
                param_init=param_init_dec,\
            )
            
        jprngkeys = jax.random.split(k4, L_enc + L_dec)
        ids = jnp.arange(L_enc+L_dec)
        self.encoder_blocks = create_encoder(jprngkeys[:L_enc], ids[:L_enc])
        self.decoder_blocks = create_decoder(jprngkeys[L_enc:], ids[L_enc:])

        self.matrix_softmax_f = matrix_softmax_f
        return

    def init_kv_cache(self, init_buffer_size : int, max_buffer_size : int, prealloc_cache : bool) -> EDTransformerKVCache:
        r"""Initialize the KV caches of all the encoder and decoder blocks in this transformer architecture.

        Return a map from decoder_id to KVCache where decoder_id is the unique integer identifier
        of each decoder block.
        """
        cache = dict(zip(\
            [d.get_id() for d in self.decoder_blocks] ,\
            [d.init_kv_cache(init_buffer_size=init_buffer_size, max_buffer_size=max_buffer_size, prealloc_cache=prealloc_cache)\
                for d in self.decoder_blocks]\
        ))
        cache.update({
            'Z' : alloc_tensor_buf(shape=(self.de,),\
                    init_len=init_buffer_size, max_len=max_buffer_size,\
                    prealloc=prealloc_cache, dtype=self.param_dtype,\
                )
        })
        return cache

    @staticmethod
    def reset_kv_cache(kv_cache : EDTransformerKVCache) -> EDTransformerKVCache:
        for k in kv_cache.keys():
            kv_cache[k] = kv_cache[k].reset_kv_cache()
        return kv_cache

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None), out_axes=nnx.Carry)
    def encoder_fwd_pass(\
        encoder : _Encoder,\
        Z : Sequence_t,\
        Mask : AttentionMaskBase,\
    ):
        Z = encoder(Z=Z, Mask=Mask)
        return Z

    
    @staticmethod
    def get_decoder_fwd_pass_fn(infer : Optional[bool] = False):
        if not infer:
            @staticmethod
            @nnx.scan(in_axes=(0, nnx.Carry, None, None, None), out_axes=nnx.Carry)
            def decoder_fwd_pass(\
                decoder : _Decoder,\
                X : Sequence_t,\
                Z : Sequence_t,\
                Mask_sa : AttentionMaskBase,\
                Mask_ca: AttentionMaskBase,\
            ):
                X = decoder(X=X, Z=Z, Mask_sa=Mask_sa, Mask_ca=Mask_ca)
                return X

            return decoder_fwd_pass
        else:
            @staticmethod
            @nnx.scan(in_axes=(0, nnx.Carry, None, None, None, nnx.Carry), out_axes=(nnx.Carry, nnx.Carry))
            def decoder_fwd_pass(\
                decoder : _Decoder,\
                X : Sequence_t,\
                Z : Sequence_t,\
                Mask_sa : AttentionMaskBase,\
                Mask_ca: AttentionMaskBase,\
                kv_cache : EDTransformerKVCache,\
            ):
                decoder_kv_cache = kv_cache[decoder.get_id()]
                X, decoder_kv_cache_updated = decoder(X=X, Z=Z, Mask_sa=Mask_sa, Mask_ca=Mask_ca, kv_cache=decoder_kv_cache)
                kv_cache[decoder.get_id()] = decoder_kv_cache_updated
                return X, kv_cache

            return decoder_fwd_pass


    def __call__(self,\
        x_tokids : Vector,\
        z_tokids : Vector,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        kv_cache : Optional[EDTransformerKVCache] = None,\
    ):
        return self.forward(\
            x_tokids=x_tokids,\
            z_tokids=z_tokids,\
            Mask_enc=Mask_enc,\
            Mask_dec_sa=Mask_dec_sa,\
            Mask_dec_ca=Mask_dec_ca,\
        )


    def _get_Z_enc(self,\
        z_tokids : Vector,\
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
        x_tokids : Vector,\
        z_tokids : Vector,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        kv_cache : Optional[EDTransformerKVCache] = None,\
    ) -> Matrix | tuple[Vector, EDTransformerKVCache]:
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

                ..note::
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
                A :math:`lz \times lz`matrix denoting the Attention Mask to be used
                in the Multi-Headed Self-Attention layer in the Encoder blocks.
            
            Mask_dec_sa:
                A :math:`lx \times lx`matrix denoting the Attention Mask to be used
                in the Multi-Headed Self-Attention layer in the Decoder blocks.
            
            Mask_dec_ca:
                A :math:`lz \times lx`matrix denoting the Attention Mask to be used
                in the Multi-Headed Cross-Attention layer in the Decoder blocks.

            kv_cache:
                KV cache that helps speed-up the inference from this transformer model. 
                If set to `None`, we are in training model, else in inference mode.

        Returns:
            When `kv_cache is None`:
                A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing the 
                conditional probabilities derived from the primary and context sequences, with the
                t-th column having the following interpretation:

                ..math::
                    
                    P[:, t] = P_{\theta}(x[t+1] | x[1:t], z) \in (0,1)^{Nv}

                where "x" is "x_tokids" and "z" is "z_tokids"; and :math:`\theta` denotes
                all the learnable parameters of this EDTransformer model.
            
            When When `kv_cache is not None`:
                1) A vector P of length :math:`Nv` representing token probabilities:

                ..math::
                    
                    P[:] = P_{\theta}(x[t+1] | x[1:t], z) \in (0,1)^{Nv}

                where "x" is "x_tokids" and "z" is the "z_tokids, and :math:`\theta` denotes
                all the (possibly already learnt) parameters of this EDTransformer model.

                2) the updated kv_cache.
        """

        if kv_cache is None:
            Z_deXlz = self._get_Z_enc(z_tokids=z_tokids, Mask_enc=Mask_enc)

            lx = x_tokids.shape[0]
            X_lxXde = jax.vmap(\
                lambda x, t: self.We_deXNv[:, x] + self.Wp_deXlmax[:, t],\
                in_axes=(0), out_axes=(0)\
            )(x_tokids, jnp.arange(lx))
            X_deXlx = X_lxXde.T
            X_deXlx = EDTransformer.get_decoder_fwd_pass_fn(infer=False)(\
                decoder=self.decoder_blocks,\
                X=X_deXlx, Z=Z_deXlz,\
                Mask_sa=Mask_dec_sa, Mask_ca=Mask_dec_ca\
            )
            
            P_NvXlx = self.matrix_softmax_f(self.Wu_NvXde @ X_deXlx)
            return P_NvXlx
        else:
            #in infer mode.
            assert(\
                Mask_enc.isin_infer_mode()\
                and Mask_dec_sa.isin_infer_mode()\
                and Mask_dec_ca.isin_infer_mode()\
            )
            x_last = x_tokids[-1]

            # this time, we need to cache the "Z_deXlz" sequence as well.
            if kv_cache['Z'].is_empty():
                Z_deXlz = self._get_Z_enc(z_tokids=z_tokids, Mask_enc=Mask_enc)
                kv_cache['Z'] = kv_cache['Z'].add_batch(Z_deXlz)
            else:
                Z_deXlz = kv_cache['Z'].get()


            x_last = x_tokids[-1]
            x_de = self.We_deXNv[:, x_last] + self.Wp_deXlmax[:, len(x_tokids)]
            X_deX1, updated_kv_cache = EDTransformer.get_decoder_fwd_pass_fn(infer=True)(\
                decoder=self.decoder_blocks,\
                X=x_de[:, None], Z=Z_deXlz,\
                Mask_sa=Mask_dec_sa, Mask_ca=Mask_dec_ca,\
                kv_cache=kv_cache,
            )
            P_NvX1 = self.matrix_softmax_f(self.Wu_NvXde @ X_deX1)
            p_Nv = P_NvX1[:, 0]
            return p_Nv, updated_kv_cache
        

    def infer(self,\
        jax_prng_key : JAX_PRNG_KEY,\
        z_tokids : jax.Array,\
        l_gen_max : int,\
        bos_token_id : int,\
        eos_token_id : int,\
        Mask_enc : AttentionMaskBase,\
        Mask_dec_sa : AttentionMaskBase,\
        Mask_dec_ca : AttentionMaskBase,\
        tau : Optional[float] = 1.,\
        kv_cache : Optional[EDTransformerKVCache] = None,\
        prealloc_cache : Optional[bool] = False,\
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

                ..note::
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

        assert(\
            Mask_enc.isin_infer_mode()\
            and Mask_dec_sa.isin_infer_mode()\
            and Mask_dec_ca.isin_infer_mode()\
        )

        if kv_cache is None:
            kv_cache = self.init_kv_cache(\
                init_buffer_size=min(32, self.l_max),\
                max_buffer_size=self.l_max,\
                prealloc_cache=prealloc_cache\
            )


        def body_fn(inp):
            x, z, kv_cache, jax_prng_key, i = inp

            p_N, new_kv_cache = self.forward(\
                x_tokids=x,\
                z_tokids=z,\
                Mask_enc=Mask_enc,\
                Mask_dec_sa=Mask_dec_sa,\
                Mask_dec_ca=Mask_dec_ca,\
                kv_cache=kv_cache,\
            )
            p_N = jnp.where(jnp.isinf(tau),\
                        jnp.full_like(p_N, 1./p_N.shape[0]),\
                        jnp.power(p_N, 1./tau)\
                    )
            k = jax.random.fold_in(key=jax_prng_key, data=i)
            sampled_toks = sample_tokens(jax_prng_key=k, p_N=p_N, n=1)
            new_x = jnp.concatenate([x, sampled_toks])
            return new_x, z, new_kv_cache, jax_prng_key, i+1

        def cond_fn(inp):
            x, z, kv_cache, jax_prng_key, i = inp
            return jnp.logical_and(i < l_gen_max, x[-1] != eos_token_id)

        x_tokids = jnp.array([bos_token_id])
        init_val = (x_tokids, z_tokids, kv_cache, jax_prng_key, 0)
        final_val = jax.lax.while_loop(cond_fun=cond_fn, body_fun=body_fn, init_val=init_val)
        final_x, final_kv_cache, _, final_i = final_val

        output_seq = final_x ## contains bos_token at the start and possibly an eos_token at the end.
        return output_seq, final_kv_cache, final_i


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

                ..note::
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
            x_tokids_lx : Vector,\
            z_tokids_lz : Vector,\
            Mask_enc : AttentionMaskBase,\
            Mask_dec_sa : AttentionMaskBase,\
            Mask_dec_ca : AttentionMaskBase,\
        ) -> float:
            P_NvXlx = model.forward(\
                x_tokids=x_tokids_lx,\
                z_tokids=z_tokids_lz,\
                Mask_enc=Mask_enc,\
                Mask_dec_sa=Mask_dec_sa,\
                Mask_dec_ca=Mask_dec_ca,\
            )
            def f(c : tuple[float, Matrix], i : tuple[float, int]) -> tuple[tuple[float, Matrix], float]:
                lt, P_NvXlx = c
                xtp1, t = i
                lt = lt + jnp.log(P_NvXlx[xtp1,t])
                return (lt, P_NvXlx), lt
            loglikelihood, _ = jax.lax.scan(\
                f=f,\
                init=(0., P_NvXlx),\
                xs=(x_tokids_lx[1:], jnp.arange(lx-1))\
            )
            return -loglikelihood

        val_and_grad_fn = nnx.value_and_grad(loss_to_minimize, argnums=0, has_aux=False)

        def process_data(\
            carry : tuple["EDTransformer", nnx.Optimizer, tuple[AttentionMaskBase, ...]],\
            inp : tuple[Vector, Vector],\
        ) -> tuple[tuple["EDTransformer", nnx.Optimizer], Any]:
            model, optimizer, attn_masks = carry
            x_tokids_lx, z_tokids_lz = inp
            loss, grads = val_and_grad_fn(model, x_tokids_lx, z_tokids_lz, *attn_masks)
            optimizer.update(model, grads)
            return (model, optimizer, attn_masks), loss
        
        def process_epoch(\
            carry : tuple["EDTransformer", nnx.Optimizer, Matrix, Matrix, tuple[AttentionMaskBase, ...]],\
            inp : int,\
        ) -> tuple[tuple["EDTransformer", nnx.Optimizer, Matrix, Matrix], Any]:
            model, optimizer, x_tokids_Nxlx, z_tokids_Nxlz, attn_masks = carry
            (model, optimizer, _), to_acc \
                = jax.lax.scan(\
                    f=process_data,\
                    init=(model, optimizer, attn_masks),\
                    xs=(x_tokids_Nxlx, z_tokids_Nxlz),\
                )
            return (model, optimizer, x_tokids_Nxlx, z_tokids_Nxlz, attn_masks), to_acc

        attn_masks = (Mask_enc, Mask_dec_sa, Mask_dec_ca)
        init_data = (model, optimizer, x_tokids_Nxlx, z_tokids_Nxlz, attn_masks)
        (final_model, *_), _ = jax.lax.scan(f=process_epoch, init=init_data, xs=jnp.arange(n_epochs))
        return final_model
##END_CLASS