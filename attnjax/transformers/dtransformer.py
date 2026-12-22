r"""Class encapsulating the Decoder-only Transformer described
the `Algorithm 10` presented in the following paper:
    
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)

This transformer architecture is usually used in generative language modeling tasks, such as GPT models.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from functools import partial

from ..core.mha import (\
    MultiHeadedSelfAttention,\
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
from ..core.kv_cache import KVCache
from ..core.mask import AttentionMaskBase

from ..utils.samplers import sample_tokens


default_param_init = jax.nn.initializers.lecun_normal()


DecoderKVCache = dict[int, KVCache]
DTransformerKVCache = dict[int, DecoderKVCache]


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
        act_mlp1 : Optional[callable] = nnx.gelu,\
        param_dtype : Optional[Any] = jnp.float32,\
        matrix_softmax : Optional[MatrixSoftmax_t] = partial(nnx.softmax, axis=0),\
        param_init : Optional[callable] = default_param_init,\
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

        self._id = id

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

        def _init_params(jax_prng_key, shape):
            return nnx.Param(param_init(jax_prng_key, shape, param_dtype))
        
        self.Wmlp1_dmlpXde = _init_params(jprngkeys[1], shape=(d_mlp, d_e))
        self.bmlp1_dmlp = _init_params(jprngkeys[2], shape=(d_mlp,1)) if use_bias_mlp1\
                            else Zero(shape=(d_mlp,1), dtype=param_dtype)
        self.act_mlp1 = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(jprngkeys[3], shape=(d_e, d_mlp))
        self.bmlp2_de = _init_params(jprngkeys[4], shape=(d_e,1)) if use_bias_mlp2\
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
        }

    @staticmethod
    def reset_kv_cache(kv_cache : DecoderKVCache) -> DecoderKVCache:
        for k in kv_cache.keys():
            kv_cache[k] = kv_cache[k].reset_kv_cache()
        return kv_cache

    
    def __call__(self,\
        X : Sequence_t,\
        Mask : AttentionMaskBase,\
        infer : Optional[bool] = False,\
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
            :math:`d_e \times l_x` matrix containing the result of applying this Decoder block.
        """

        if not infer:
            #forward pass as in the training mode
            assert(not Mask.isin_infer_mode())
            
            X_deXlx = X

            X_deXlx = jax.vmap(\
                    lambda z_de: self.layer_norm1(e=z_de),\
                    in_axes=(1), out_axes=(1)\
                )(X_deXlx)
            X_deXlx = X_deXlx + self.mhsa(X=X_deXlx, Mask=Mask)
            X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm2(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
            X_deXlx = X_deXlx + self.Wmlp2_deXdmlp @ self.act_mlp1(\
                self.Wmlp1_dmlpXde@X_deXlx + self.bmlp1_dmlp\
            ) + self.bmlp2_de
            return X_deXlx

        else:

            ## running in inference mode.

            assert( Mask.isin_infer_mode() )

            X_deX1 = X
            assert(len(X_deX1.shape) == 2 and X_deX1.shape[1] == 1)

            X_deX1 = self.layer_norm1(e=X_deX1[:,0])[:, None]

            #get current kv-cache for mhsa
            mha_kv_cache = kv_cache[0]
            v_deX1, mha_kv_cache = self.mhsa(X=X_deX1, Mask=Mask, kv_cache=mha_kv_cache)
            #update kv-cache of mhsa
            kv_cache[0] = mha_kv_cache
            
            X_deX1 = X_deX1 + v_deX1
            X_deX1 = self.layer_norm2(e=X_deX1[:,0])[:, None]
            X_deX1 = X_deX1 + self.Wmlp2_deXdmlp @ self.act_mlp1(\
                self.Wmlp1_dmlpXde@X_deX1 + self.bmlp1_dmlp\
            ) + self.bmlp2_de
            return X_deX1, kv_cache
            


    def get_id(self,) -> int:
        return self._id
##END_CLASS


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
        param_dtype : Optional[Any] = jnp.float32,\
        param_init : Optional[callable] = default_param_init,\
    ):
        r"""Initialize the DTransformer. 
        Arguments are self-explanatory.
        """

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


    def init_kv_cache(self, init_buffer_size : int, max_buffer_size : int, prealloc_cache : bool) -> DTransformerKVCache:
        r"""Initialize the KV caches of all the decoder blocks in this transformer architecture.

        Return a map from decoder_id to KVCache where decoder_id is the unique integer identifier
        of each decoder block.
        """
        return dict(zip(\
            [d.get_id() for d in self.decoder_blocks],\
            [d.init_kv_cache(init_buffer_size=init_buffer_size, max_buffer_size=max_buffer_size, prealloc_cache=prealloc_cache)\
              for d in self.decoder_blocks]\
        ))

    @staticmethod
    def reset_kv_cache(kv_cache : DTransformerKVCache) -> DTransformerKVCache:
        for k in kv_cache.keys():
            kv_cache[k] = kv_cache[k].reset_kv_cache()
        return kv_cache

    @staticmethod
    def get_decoder_fwd_pass_fn(infer : Optional[bool] = False):
        if not infer:
            @staticmethod
            @nnx.scan(in_axes=(0, nnx.Carry, None), out_axes=nnx.Carry)
            def decoder_fwd_pass(\
                decoder : _Decoder,\
                X : Sequence_t,\
                Mask : AttentionMaskBase,\
            ) -> Sequence_t:
                X = decoder(X=X, Mask=Mask, infer=False)
                return X

            return decoder_fwd_pass
        else:
            @staticmethod
            @nnx.scan(in_axes=(0, nnx.Carry, None, nnx.Carry), out_axes=(nnx.Carry, nnx.Carry))
            def decoder_fwd_pass(\
                decoder : _Decoder,\
                X : Sequence_t,\
                Mask : AttentionMaskBase,\
                kv_cache : DTransformerKVCache,\
            ) -> tuple[Sequence_t, KVCache]:
                decoder_kv_cache = kv_cache[decoder.get_id()]
                X, decoder_kv_cache_updated = decoder(X=X, Mask=Mask, infer=True, kv_cache=decoder_kv_cache)
                kv_cache[decoder.get_id()] = decoder_kv_cache_updated
                return X, kv_cache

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
        x_tokids : jax.Array,\
        Mask : AttentionMaskBase,\
        infer : Optional[bool] = False,\
        kv_cache : Optional[DTransformerKVCache] = None,\
    ) -> Matrix | tuple[Vector, DTransformerKVCache]:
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
            
            infer:
                (bool) If False, then run the forward pass as in training the model; if True, 
                then run the forward pass as if generating a sequence from the trained model (possibly starting 
                from an initial prompt). In this case, a kv_cache helps.
            
            kv_cache:
                KV cache that helps speed-up the inference from this transformer model. 
                If set to `None`, then, no benefits of KV caching are taken (a very unlikely scenario).

        Returns:
            When `infer = False or kv_cache is None`:

                A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing the 
                conditional probabilities derived from the primary and context sequences, with the
                t-th column having the following interpretation:

                ..math::
                    
                    P[:, t] = P_{\theta}(x[t+1] | x[1:t]) \in (0,1)^{Nv}

                where "x" is "x_tokids", and :math:`\theta` denotes
                all the learnable parameters of this DTransformer model.
            
            When `infer = True and kv_cache is not None`
                1) A vector P of length :math:`Nv` representing token probabilities:
                ..math::
                    
                    P[:] = P_{\theta}(x[t+1] | x[1:t]) \in (0,1)^{Nv}

                where "x" is "x_tokids", and :math:`\theta` denotes
                all the (possibly already learnt) parameters of this DTransformer model.

                2) the updated kv_cache.
        """

        if not infer:
            assert(not Mask.isin_infer_mode())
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
            # infer == True
            assert(Mask.isin_infer_mode())
            x_last = x_tokids[-1]
            x_de = self.We_deXNv[:, x_last] + self.Wp_deXlmax[:, len(x_tokids)]
            x_dex1, updated_kv_cache = DTransformer.get_decoder_fwd_pass_fn(infer=True)(\
                decoder=self.decoder_blocks,\
                X=x_de[:, None],\
                Mask=Mask,\
                kv_cache=kv_cache,\
            )

            x_dex1 = self.layer_norm_f(e=x_dex1[:,0])[:, None]
            P_NvX1 = self.matrix_softmax_f(self.Wu_NvXde @ x_dex1)
            p_Nv = P_NvX1[:, 0]
            return p_Nv, updated_kv_cache
        

    def infer(self,\
        jax_prng_key : JAX_PRNG_KEY,\
        x_tokids : jax.Array,\
        l_gen : int,\
        Mask : AttentionMaskBase,\
        tau : Optional[float] = 1.,\
        kv_cache : Optional[DTransformerKVCache] = None,\
        prealloc_cache : Optional[bool] = False,\
    ) -> Sequence_t | tuple[Sequence_t, ...]:
        r"""Prompting a trained model and using it for prediction.

        Implementation of the `Algorithm 14` presented in the following paper:
        
            Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
            (https://arxiv.org/pdf/2207.09238)
        
        Args:
            jax_prng_key:
                (jax.Array) jax PRNG key used for random sampling step in the autoregressive generation.

            x_tokids:
                (jax.Array) The prompt sequence: an array of shape (lx,) containing the token ids, i.e., elements
                in the set :math:`{1, 2, ..., Nv}` where :math:`Nv \in \mathbb{N}` is the
                size of the vocabulary (i.e., total number of distinct tokens used to tokenize
                strings like `x`).

                ..note::
                    Note that if "x" is an actual/real sequence, it is first tokenized
                    into a sequence of tokens (say, "x_toks"). Each of the tokens in "x_toks" is replaced by 
                    its unique id :math:`\in \mathbb{N}` -- referred to as "x_tokids"; which is then
                    fed as an argument to this transformer.
            
            l_gen:
                (int) the maximum allowable length of the generated sequence.
            
            Mask:
                An instance of the AttentionMaskBase (data)class containing the logic to 
                obtain the the Attention Mask to be used by the Multi-headed Self-Attention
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
            The autoregressively sampled sequence for the input prompt `x_tokids`, along with
            any other bookkeeping information.
        """

        assert( Mask.isin_infer_mode() )

        if kv_cache is None:
            kv_cache = self.init_kv_cache(\
                init_buffer_size=min(32, self.l_max),\
                max_buffer_size=self.l_max,\
                prealloc_cache=prealloc_cache\
            )

        def body_fn(inp):
            x, kv_cache, jax_prng_key, i = inp

            p_N, new_kv_cache = self.forward(x_tokids=x, Mask=Mask, infer=True, kv_cache=kv_cache)
            p_N = jnp.where(jnp.isinf(tau),\
                        jnp.full_like(p_N, 1./p_N.shape[0]),\
                        jnp.power(p_N, 1./tau)\
                    )
            k = jax.random.fold_in(key=jax_prng_key, data=i)
            sampled_toks = sample_tokens(jax_prng_key=k, p_N=p_N, n=1)
            new_x = jnp.concatenate([x, sampled_toks])
            return new_x, new_kv_cache, jax_prng_key, i+1

        def cond_fn(inp):
            x, kv_cache, jax_prng_key, i = inp
            return i < l_gen

        init_val = (x_tokids, kv_cache, jax_prng_key, 0)
        final_val = jax.lax.while_loop(cond_fun=cond_fn, body_fun=body_fn, init_val=init_val)
        final_x, final_kv_cache, _, final_i = final_val

        output_seq = final_x[len(x_tokids):]
        return output_seq, final_kv_cache, final_i
    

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

        assert(not Mask.isin_infer_mode())

        lx = x_tokids_Nxlx.shape[1]

        def loss_to_minimize(\
            model : "DTransformer",\
            x_tokids_lx : Vector,\
            Mask : AttentionMaskBase,\
        ) -> float:
            P_NvXlx = model.forward(\
                x_tokids=x_tokids_lx,\
                Mask=Mask,\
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
            carry : tuple["DTransformer", nnx.Optimizer, tuple[AttentionMaskBase, ...]],\
            inp : tuple[Vector, Vector],\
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