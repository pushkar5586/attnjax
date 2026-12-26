r"""Class encapsulating the Decoder-only Transformer described
the `Algorithm 10` presented in the following paper:
    
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)

This transformer architecture is usually used in generative language modeling tasks, such as GPT models.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from dataclasses import dataclass, replace as dc_replace
from functools import partial

from ..core.mha import (\
    MultiHeadedSelfAttention,\
)
from ..core.layer_norm import LayerNorm

from ..utils.checks import jaxassert
from typing import Optional, Any, Type, Callable
from ..core.types import (\
    JAX_PRNG_KEY,\
    Array,\
    Matrix,\
    Sequence_t,\
    MatrixSoftmax_t,\
    Zero,\
)
from ..core.kv_cache import KVCache
from ..core.mask import AttentionMaskBase

from ..utils.samplers import sample_tokens


default_param_init = jax.nn.initializers.lecun_normal()

#---------------------------------------------

@partial(jax.tree_util.register_dataclass,
            data_fields=['mhsa_kv_cache'],
            meta_fields=[],
        )
@dataclass(frozen=True)
class DecoderKVCache:
    mhsa_kv_cache : KVCache # Batched KVCache

    def reset_kv_caches(self,) -> "DecoderKVCache":
        return DecoderKVCache(
            mhsa_kv_cache=self.mhsa_kv_cache.reset(),\
        )
##END_CLASS

#---------------------------------------------

@partial(jax.tree_util.register_dataclass,
            data_fields=['decoder_kv_caches'],
            meta_fields=[],
        )
@dataclass(frozen=True)
class DTransformerKVCache:
    decoder_kv_caches : DecoderKVCache # Batched DecoderKVCaches

    def reset_kv_caches(self,) -> "DTransformerKVCache":
        return DTransformerKVCache(\
            decoder_kv_caches=self.decoder_kv_caches.reset_kv_caches(),\
        )
##END_CLASS

#---------------------------------------------


class _Decoder(nnx.Module):
    r"""Class encapsulating the Decoder layer of the Decoder-only Transformer described
    in steps 5-8 of the `Algorithm 10` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        id : int,\
        h_sa : int,\
        d_e : int,\
        d_mlp : int,\
        d_attn_sa : int,\
        d_mid_sa : int,\
        jax_prng_key : JAX_PRNG_KEY,\
        use_bias_q_sa : Optional[bool] = False,\
        use_bias_k_sa : Optional[bool] = False,\
        use_bias_v_sa : Optional[bool] = False,\
        use_bias_o_sa : Optional[bool] = False,\
        use_bias_mlp1 : Optional[bool] = False,\
        use_bias_mlp2 : Optional[bool] = False,\
        act_mlp1 : Optional[Callable] = nnx.gelu,\
        param_dtype : Optional[Type] = jnp.float32,\
        matrix_softmax : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init : Optional[Callable] = default_param_init,\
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
            d_e:
                (int) the dimension of token vectors in the context sequence (refered to by `Z`
                in the algorithm's description).
            d_mlp:
                (int) the dimension of the space in which the first MLP layer project their inputs and the 
                second mlp layer acts on.
            d_attn_sa:
                (int) the dimenion of the key and the query vectors used by the multi-headed self-attention layer
            d_mid_sa:
                (int) the dimension of the value token-vectors output by each head of the multi-headed self-attention layer.
            jax_prng_key:
                (jax.Array) is a jax PRNG key, typically generated using `jax.random.key(<seed>)`.

            use_bias_q_sa:
                (bool) True if a bias term be used to obtain `query` vectors in the multi-headed self-attention layer; else, False.
            use_bias_k_sa:
                (bool) True if a bias term be used to obtain `key` vectors in the multi-headed self-attention layer; else, False.
            use_bias_v_sa:
                (bool) True if a bias term be used to obtain `value` vectors in the multi-headed self-attention layer; else, False.
            use_bias_o_sa:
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

        self.id = nnx.Variable(id)

        self.param_dtype = param_dtype

        jprngkeys = jax.random.split(jax_prng_key, 5)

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

        def _init_params(jax_prng_key, shape, dtype=self.param_dtype):
            return nnx.Param(param_init(jax_prng_key, shape, dtype))
        
        self.Wmlp1_dmlpXde = _init_params(jprngkeys[1], shape=(d_mlp, d_e))
        self.bmlp1_dmlpX1  = _init_params(jprngkeys[2], shape=(d_mlp,1)) if use_bias_mlp1\
                             else Zero(shape=(d_mlp,1), dtype=param_dtype)
        self.act_mlp1 = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(jprngkeys[3], shape=(d_e, d_mlp))
        self.bmlp2_deX1    = _init_params(jprngkeys[4], shape=(d_e,1)) if use_bias_mlp2\
                             else Zero(shape=(d_e,1), dtype=param_dtype)
        
        return

    def init_kv_cache(self, init_buffer_size : int, max_buffer_size : int, prealloc_cache : bool) -> DecoderKVCache:
        r"""Initialize the KV caches of all the decoder blocks in this transformer architecture.

        Return a map from decoder_id to KVCache where decoder_id is the unique integer identifier
        of each decoder block.
        """
        mhsa_kv_cache = self.mhsa.init_kv_cache(\
                    init_buffer_size=init_buffer_size,\
                    max_buffer_size=max_buffer_size,\
                    prealloc_cache=prealloc_cache,\
                    is_Z_static=False,\
        )
        return DecoderKVCache(mhsa_kv_cache=mhsa_kv_cache)
                
    @staticmethod
    def reset_kv_cache(kv_cache : DecoderKVCache) -> DecoderKVCache:
        for k in kv_cache.keys():
            kv_cache[k] = kv_cache[k].reset_kv_cache()
        return kv_cache

    
    def __call__(self,\
        X : Sequence_t,\
        Mask : AttentionMaskBase,\
        kv_cache : Optional[DecoderKVCache] = None,\
    ) -> Sequence_t | tuple[Sequence_t, KVCache]:
        r"""Run the Decoder block across a given sequences ``X`` with Attention
        mask matrices ``Mask_sa``.

        See the steps 5-8 in `Algorithm 10` of the afore-referred paper.

        Args:
            X:
                A :math:`d_e \times l_x` matrix containing the sequence X.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Mask:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer.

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
            #forward pass as in the training mode
            jaxassert( jnp.logical_not(Mask.isin_infer_mode()) )
            
            X_deXlx = X

            X_deXlx = jax.vmap(\
                    lambda z_de: self.layer_norm1(e=z_de),\
                    in_axes=(1), out_axes=(1)\
                )(X_deXlx)
            Vtilda_deXlx = self.mhsa(X=X_deXlx, Mask=Mask)
            X_deXlx = X_deXlx + Vtilda_deXlx
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm2(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            X_deXlx = X_deXlx + (\
                self.Wmlp2_deXdmlp @ self.act_mlp1(\
                self.Wmlp1_dmlpXde @ X_deXlx + self.bmlp1_dmlpX1\
                ) + self.bmlp2_deX1\
            )
            return X_deXlx
        else:

            ## running in inference mode.

            jaxassert( Mask.isin_infer_mode() )

            X_deX1 = X
            jaxassert(jnp.logical_and(len(X_deX1.shape) == 2, X_deX1.shape[1] == 1))

            X_deX1 = self.layer_norm1(e=X_deX1[:,0])[:, None]
            Vtilda_deX1, mhsa_kv_cache = self.mhsa(X=X_deX1, Mask=Mask, kv_cache=kv_cache.mhsa_kv_cache)
            X_deX1 = X_deX1 + Vtilda_deX1
            X_deX1 = self.layer_norm2(e=X_deX1[:,0])[:, None]
            X_deX1 = X_deX1 + (\
                self.Wmlp2_deXdmlp @ self.act_mlp1(\
                self.Wmlp1_dmlpXde @ X_deX1 + self.bmlp1_dmlpX1\
                ) + self.bmlp2_deX1\
            )
            return X_deX1, DecoderKVCache(mhsa_kv_cache=mhsa_kv_cache)
            


    def get_id(self,) -> int:
        return self.id
##END_CLASS

#---------------------------------------------

class DTransformer(nnx.Module):
    r"""Class encapsulating the Decoder-only Transformer described
    the `Algorithm 10` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)

    Typically used in generative language modeling tasks, as in GPT.
    """

    def __init__(self,\
        jax_prng_key : JAX_PRNG_KEY,\
        l_max : int, N_v : int,\
        L_dec : int, d_e : int, \
        #Decoder Layer Arguments:
        h_sa_dec : int,\
        d_attn_sa_dec : int,\
        d_mid_sa_dec : int,\
        d_mlp_dec : int,\
        use_bias_q_sa_dec : Optional[bool] = False,\
        use_bias_k_sa_dec : Optional[bool] = False,\
        use_bias_v_sa_dec : Optional[bool] = False,\
        use_bias_o_sa_dec : Optional[bool] = False,\
        use_bias_mlp1_dec : Optional[bool] = False,\
        use_bias_mlp2_dec : Optional[bool] = False,\
        act_mlp1_dec : Optional[callable] = nnx.gelu,\
        matrix_softmax_dec : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init_dec : Optional[callable] = default_param_init,\
        #Final Layer:
        matrix_softmax_f : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        #All other params:
        param_dtype : Optional[Type] = jnp.float32,\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initialize the DTransformer. 
        Arguments are self-explanatory.
        """

        self.lmax = nnx.Variable(l_max)
        self.Nv = nnx.Variable(N_v)

        k1, k2, k3, k4 = jax.random.split(jax_prng_key, 4)

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))

        self.We_deXNv   = _init_params(k1, shape=(d_e, N_v))
        self.Wp_deXlmax = _init_params(k2, shape=(d_e, l_max))
        self.Wu_NvXde   = _init_params(k3, shape=(N_v, d_e)) ## is set to the transpose of We_deXNv by many.
        
        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_decoder(jax_prng_key, decoder_id) -> _Decoder:
            return _Decoder(
                id=decoder_id,\
                h_sa=h_sa_dec,\
                d_e=d_e,\
                d_mlp=d_mlp_dec,\
                d_attn_sa=d_attn_sa_dec,\
                d_mid_sa=d_mid_sa_dec,\
                jax_prng_key=jax_prng_key,\
                use_bias_q_sa=use_bias_q_sa_dec,\
                use_bias_k_sa=use_bias_k_sa_dec,\
                use_bias_v_sa=use_bias_v_sa_dec,\
                use_bias_o_sa=use_bias_o_sa_dec,\
                use_bias_mlp1=use_bias_mlp1_dec,\
                use_bias_mlp2=use_bias_mlp2_dec,\
                act_mlp1=act_mlp1_dec,\
                param_dtype=param_dtype,\
                matrix_softmax=matrix_softmax_dec,\
                param_init=param_init_dec,\
            )

        
        self.decoder_blocks = create_decoder(jax.random.split(k4, L_dec), jnp.arange(L_dec))

        self.layer_norm_f = LayerNorm(\
            d_e=d_e,\
            param_dtype=param_dtype,\
        )

        self.matrix_softmax_f = matrix_softmax_f
        return


    def init_kv_cache(self,\
        init_buffer_size : int,\
        max_buffer_size : int,\
        prealloc_cache : bool,\
    ) -> DTransformerKVCache:
        r"""Initialize the KV caches of all the decoder blocks in this transformer architecture.

        Return a map from decoder_id to KVCache where decoder_id is the unique integer identifier
        of each decoder block.
        """

        @nnx.vmap(in_axes=(0), out_axes=(0))
        def init_decoder_kv_cache(decoder):
            return decoder.init_kv_cache(init_buffer_size, max_buffer_size, prealloc_cache)
        decoder_kv_caches = init_decoder_kv_cache(self.decoder_blocks)
        
        return DTransformerKVCache(decoder_kv_caches=decoder_kv_caches)

    @staticmethod
    def reset_kv_cache(kv_cache : DTransformerKVCache) -> DTransformerKVCache:

        @nnx.vmap(in_axes=(0), out_axes=(0))
        def reset_decoder_kv_cache(decoder_kv_cache):
            return decoder_kv_cache.reset_kv_caches()

        decoder_kv_caches = reset_decoder_kv_cache(kv_cache.decoder_kv_caches)
        return DTransformerKVCache(decoder_kv_caches=decoder_kv_caches)
    

    @staticmethod
    def get_decoder_fwd_pass_fn(infer : Optional[bool] = False) -> Callable:
        if not infer:
            @staticmethod
            @nnx.scan(in_axes=(0, nnx.Carry, None), out_axes=nnx.Carry)
            def decoder_fwd_pass(\
                decoder : _Decoder,\
                X : Sequence_t,\
                Mask : AttentionMaskBase,\
            ) -> Sequence_t:
                X = decoder(X=X, Mask=Mask)
                return X

            return decoder_fwd_pass
        else:
            @staticmethod
            @nnx.scan(in_axes=(0, nnx.Carry, None, 0), out_axes=(nnx.Carry, 0))
            def decoder_fwd_pass(\
                decoder : _Decoder,\
                X : Sequence_t,\
                Mask : AttentionMaskBase,\
                decoder_kv_cache : DTransformerKVCache,\
            ) -> tuple[Sequence_t, KVCache]:
                X, decoder_kv_cache\
                    = decoder(X=X, Mask=Mask, kv_cache=decoder_kv_cache)
                return X, decoder_kv_cache

            return decoder_fwd_pass
    

    def __call__(self,\
        x_tokids : jax.Array,\
        Mask : AttentionMaskBase,\
        infer : Optional[bool] = False,\
        kv_cache : Optional[DTransformerKVCache] = None,\
    ):
        return self.forward(\
            x_tokids=x_tokids,\
            Mask=Mask,\
            infer=infer,\
            kv_cache=kv_cache,\
        )

    def forward(self,\
        x_tokids : Array,\
        Mask : AttentionMaskBase,\
        kv_cache : Optional[DTransformerKVCache] = None,\
        curr_seqlen : int = None,\
    ) -> Matrix | tuple[Array, DTransformerKVCache]:
        r"""Forward pass of the DTransformer as described in steps 1-11 of ``Algorithm 10``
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
            
            Mask:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Decoder blocks.
            
            kv_cache:
                KV cache that helps speed-up the inference from this transformer model. 
                If set to `None`, we are in training model, else in inference mode.

        Returns:
            When `kv_cache is None`:

                A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing the 
                conditional probabilities derived from the primary and context sequences, with the
                t-th column having the following interpretation:

                ..math::
                    
                    P[:, t] = P_{\theta}(x[t+1] | x[1:t]) \in (0,1)^{Nv}

                where "x" is "x_tokids", and :math:`\theta` denotes
                all the learnable parameters of this DTransformer model.
            
            When `kv_cache is not None`:
                1) A vector P of length :math:`Nv` representing token probabilities:
                ..math::
                    
                    P[:] = P_{\theta}(x[t+1] | x[1:t]) \in (0,1)^{Nv}

                where "x" is "x_tokids", and :math:`\theta` denotes
                all the (possibly already learnt) parameters of this DTransformer model.

                2) the updated kv_cache.
        """

        if kv_cache is None:
            jaxassert(jnp.logical_not(Mask.isin_infer_mode()))

            lx = x_tokids.shape[0]
            X_lxXde = jax.vmap(\
                lambda x, t: self.We_deXNv[:, x] + self.Wp_deXlmax[:, t],\
                in_axes=(0), out_axes=(0)\
            )(x_tokids, jnp.arange(lx))
            X_deXlx = X_lxXde.T
            X_deXlx = DTransformer.get_decoder_fwd_pass_fn(infer=False)(\
                decoder=self.decoder_blocks,\
                X=X_deXlx,\
                Mask=Mask,\
            )

            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm_f(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            
            P_NvXlx = self.matrix_softmax_f(self.Wu_NvXde @ X_deXlx)
            return P_NvXlx
        else:
            #in infer mode.
            jaxassert(Mask.isin_infer_mode())
            jaxassert(jnp.logical_and(len(x_tokids.shape) == 1, x_tokids.shape[0] ==1))

            x_last = x_tokids[-1]
            x_de = self.We_deXNv[:, x_last] + self.Wp_deXlmax[:, curr_seqlen]
            x_dex1, decoder_kv_caches = DTransformer.get_decoder_fwd_pass_fn(infer=True)(\
                decoder=self.decoder_blocks,\
                X=x_de[:, None],\
                Mask=Mask,\
                decoder_kv_cache=kv_cache.decoder_kv_caches,\
            )

            x_dex1 = self.layer_norm_f(e=x_dex1[:,0])[:, None]
            P_NvX1 = self.matrix_softmax_f(self.Wu_NvXde @ x_dex1)
            p_Nv = P_NvX1[:, 0]
            return p_Nv, DTransformerKVCache(decoder_kv_caches=decoder_kv_caches)
        

    @staticmethod
    def infer(\
        transformer : "DTransformer",\
        jax_prng_key : JAX_PRNG_KEY,\
        prompt_x_tokids : Array,\
        l_gen_max : int,\
        eos_token_id : int,\
        Mask : AttentionMaskBase,\
        tau : Optional[float],\
        _test_infer_impl : Optional[bool] = False,\
        _test_x_tokids : Optional[Array] = None,\
    ) -> tuple[Sequence_t, ...]:
        r"""Prompting a trained model and using it for prediction.

        Implementation of the `Algorithm 14` presented in the following paper:
        
            Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
            (https://arxiv.org/pdf/2207.09238)
        
        Args:
            jax_prng_key:
                (jax.Array) jax PRNG key used for random sampling step in the autoregressive generation.

            prompt_x_tokids:
                (jax.Array) The prompt sequence: an array of shape (lx,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `x`).

                ..note::
                    Note that if "x" is an actual/real sequence, it is first tokenized
                    into a sequence of tokens (say, "x_toks"). Each of the tokens in "x_toks" is replaced by 
                    its unique id :math:`\in \mathbb{N}` -- referred to as "x_tokids"; which is then
                    fed as an argument to this transformer.
            
            l_gen_max:
                (int) the maximum allowable length of the generated sequence.
            
            eos_token_id:
                (int) an integer denoting the token of `eos_token` (i.e., the end-of-sentence) used
                while training this transformer model.
                
            Mask:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Decoder blocks.

            tau:
                (float) temperature paramter :math:`\in (0, \infty)`.

                tau = 1 => faithful sampling.
                tau = jnp.inf => uniform sampling.
            
        Returns:
            The autoregressively sampled sequence for the input prompt `x_tokids`, along with
            any other bookkeeping information.
        """

        jaxassert( Mask.isin_infer_mode() )

        if _test_infer_impl: jaxassert( _test_x_tokids is not None)

        #Initilize the KV caches with the Keys and Values of the prompt sequence.
        kv_cache = transformer.init_kv_cache(\
            init_buffer_size=l_gen_max,\
            max_buffer_size=l_gen_max,\
            prealloc_cache=True,\
        )

        #
        # First, we populate the kv cache by running the transformer over the prompt sequence through it.
        # but we don't generate/sample anything in this stage.
        #
        @nnx.scan(in_axes=(None, 0, None, 0, nnx.Carry), out_axes=(nnx.Carry))
        def populate_kv_cache(transformer, x_tok, mask, curr_seqlen, carry):
            kv_cache, _ = carry
            p_Nv, kv_cache = transformer.forward(\
                x_tokids=x_tok, Mask=mask,\
                kv_cache=kv_cache, curr_seqlen=curr_seqlen,\
            )
            return (kv_cache, p_Nv)

        (kv_cache, last_p_Nv) = populate_kv_cache(\
            transformer=transformer,\
            x_tok=prompt_x_tokids[:, None],\
            mask=Mask,\
            curr_seqlen=jnp.arange(len(prompt_x_tokids)),\
            carry=(kv_cache, jnp.zeros(transformer.Nv)),\
        )

        #
        # Second, we generate new sequence:
        #
        def body_fn(inp):
            (\
                transformer,\
                jax_prng_key,\
                mask,
                p_N,\
                kv_cache,\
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
                    Mask=mask,\
                    kv_cache=kv_cache,\
                    curr_seqlen=curr_write_index,\
                )

            if _test_infer_impl:
                _P_NvxL = _P_NvxL.at[:, _i].set(p_N)
            
            return (\
                transformer,\
                jax_prng_key,\
                mask,\
                p_N,\
                kv_cache,\
                curr_x_tokids, curr_write_index+1, n_writes+1,\
                _test_x_tokids, _i+1, _P_NvxL,\
            )
        
        def cond_fn(inp):
            (\
                transformer,\
                jax_prng_key,\
                mask,
                p_N,\
                kv_cache,\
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
            Mask,\
            last_p_Nv,\
            kv_cache,\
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
            _, _, _, last_p_Nv, kv_cache,\
            curr_x_toks, final_write_index, n_writes,\
            _test_x_tokids, _i, _P_NvxL,\
         ) = final_val

        if _test_infer_impl:
            infer_P_NvxL = _P_NvxL[:, :_i]
            fwd_P_NvXLlong = transformer.forward(\
                x_tokids=jnp.concatenate([prompt_x_tokids, _test_x_tokids], axis=0),\
                Mask=Mask.set_infer_mode(False),\
            )
            fwd_P_NvXL = fwd_P_NvXLlong[:, len(prompt_x_tokids):]
            allclose = jnp.allclose(infer_P_NvxL, fwd_P_NvXL)
            print("\n--->> ALLCLOSE: ", allclose, "\n")
            if not allclose:
                print("\n\n INFER vs FWD match failed. Showing limited preview of the probabilities ->")
                print("infer_P_NvxL.shape, fwd_P_NvXL.shape -> ", infer_P_NvxL.shape, fwd_P_NvXL.shape)
                print('\n INFER:')
                print(infer_P_NvxL[:5, :5])
                print('\n FWD:')
                print(fwd_P_NvXL[:5, :5])



        start = start_write_index
        end = final_write_index
        output_seq = curr_x_toks.at[start:end].get()
        #return curr_x_toks, start, end
        return output_seq
    

    @staticmethod
    def train(\
        model : "DTransformer",\
        optimizer : "nnx.Optimizer",\
        x_tokids_Nxlx : Matrix,\
        Mask : AttentionMaskBase,\
        n_epochs : int = 1000,\
    ) -> tuple["DTransformer", Any]:
        r"""Implementation of the canonical DTraining ``Algorithm 13``
        presented in the following paper:

            Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
            (https://arxiv.org/pdf/2207.09238)


        Let the training data be represented as follows: :math:`x_{1:N_{data}}`.

        Args:
            model:
                (nnx.Module) A transformer model of type implemented by this DTransformer class.
            
            optimizer:
                (nnx.Optimizer) An nnx.Optimizer to train the model.
            
            x_tokids_Nxlx:
                (jax.Array/Matrix) a Matrix with i-th row (:math:`i \in {1, ..., N}`) denotes the primary sequence
                from the i-th entry in the training data: :math:`x_{1:N_{data}}`.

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

            Mask:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
                layer in the Decoder blocks.
            
            n_epochs:
                (int) the number of epochs (see Algorithm 13).

        Returns:
            (tuple) the input model but with updated parameters along with any other info of interest (such as training loss, etc.)
        """

        jaxassert(jnp.logical_not( Mask.isin_infer_mode()))

        lx = x_tokids_Nxlx.shape[1]

        def loss_to_minimize(\
            model : "DTransformer",\
            x_tokids_lx : Array,\
            Mask : AttentionMaskBase,\
        ) -> float:
            P_NvXlx = model.forward(\
                x_tokids=x_tokids_lx,\
                Mask=Mask,\
            )
            def f(c : tuple[float, Matrix], i : tuple[int, int]) -> tuple[tuple[float, Matrix], float]:
                curr_sumLogLL, P_NvXlx = c
                x_tok_tPlus1, t = i
                new_sumLogLL = curr_sumLogLL + jnp.log(P_NvXlx[x_tok_tPlus1,t])
                return (new_sumLogLL, P_NvXlx), new_sumLogLL
            (loglikelihood, _), _ = jax.lax.scan(\
                f=f,\
                init=(0., P_NvXlx),\
                xs=(x_tokids_lx[1:], jnp.arange(lx-1))\
            )
            return -loglikelihood

        val_and_grad_fn = nnx.value_and_grad(loss_to_minimize, argnums=0, has_aux=False)

        def process_data(\
            carry : tuple["DTransformer", nnx.Optimizer, tuple[AttentionMaskBase, ...]],\
            inp : Array,\
        ) -> tuple[tuple["DTransformer", nnx.Optimizer], Any]:
            model, optimizer, attn_masks = carry
            x_tokids_lx = inp
            loss, grads = val_and_grad_fn(model, x_tokids_lx, *attn_masks)
            optimizer.update(model, grads)
            return (model, optimizer, attn_masks), loss
        
        def process_epoch(\
            carry : tuple["DTransformer", nnx.Optimizer, Matrix, tuple[AttentionMaskBase, ...]],\
            inp : int,\
        ) -> tuple[tuple["DTransformer", nnx.Optimizer, Matrix], Any]:
            model, optimizer, x_tokids_Nxlx, attn_masks = carry
            (model, optimizer, _), to_acc \
                = jax.lax.scan(\
                    f=process_data,\
                    init=(model, optimizer, attn_masks),\
                    xs=x_tokids_Nxlx,\
                )
            return (model, optimizer, x_tokids_Nxlx, attn_masks), to_acc

        attn_masks = (Mask,)
        init_data = (model, optimizer, x_tokids_Nxlx, attn_masks)
        (final_model, *_), _ = jax.lax.scan(f=process_epoch, init=init_data, xs=jnp.arange(n_epochs))
        return final_model
##END_CLASS