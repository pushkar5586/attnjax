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

from ..core.types import (\
    Sequence_t,\
    AttentionMask_t,\
    MatrixSoftmax_t,\
    Zero,\
)

default_param_init = jax.nn.initializers.lecun_normal()


class _Decoder(nnx.Module):
    r"""Class encapsulating the Decoder layer of the Decoder-only Transformer described
    in steps 5-8 of the `Algorithm 10` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        h_sa : int,\
        d_e : int,\
        d_mlp : int,\
        d_attn_sa : int,\
        d_mid_sa : int,\
        rngs : nnx.Rngs,\
        use_bias_q_sa=False, use_bias_k_sa=False, use_bias_v_sa=False, use_bias_o_sa=False,\
        use_bias_mlp1=False, use_bias_mlp2=False,\
        act_mlp1 : callable = nnx.gelu,\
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
            rngs:
                (nnx.Rngs) is an nnx PRNG generator object. It should contain a stream named `params`.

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

        self.mhsa = MultiHeadedSelfAttention(\
            h=h_sa,\
            d_x=d_e, d_attn=d_attn_sa, d_mid=d_mid_sa,\
            d_out=d_e,\
            rngs=rngs,\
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
            rngs=rngs,\
            param_dtype=param_dtype,\
            param_init=param_init,\
        )

        self.layer_norm2 = LayerNorm(\
            d_e=d_e,\
            rngs=rngs,\
            param_dtype=param_dtype,\
            param_init=param_init,\
        )

        def _init_params(rngs, shape):
            return nnx.Param(param_init(rngs.params(), shape, param_dtype))
        
        self.Wmlp1_dmlpXde = _init_params(rngs, shape=(d_mlp, d_e))
        self.bmlp1_dmlp = _init_params(rngs, shape=(d_mlp,)) if use_bias_mlp1\
                            else Zero(shape=(d_mlp,), dtype=param_dtype)
        self.act_mlp1 = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(rngs, shape=(d_e, d_mlp))
        self.bmlp2_de = _init_params(rngs, shape=(d_e,)) if use_bias_mlp2\
                           else Zero(shape=(d_e,), dtype=param_dtype)
        
        return

    def __call__(self,\
        X : Sequence_t,\
        Mask_sa : AttentionMask_t,\
    ):
        r"""Run the Decoder block across a given sequences ``X`` with Attention
        mask matrices ``Mask_sa``.

        See the steps 5-8 in `Algorithm 10` of the afore-referred paper.

        Args:
            X:
                A :math:`d_e \times l_x` matrix containing the sequence X.
                The columns denote the embedding vectors, and the sequence reads from
                left to right.
            
            Mask_sa:
                A :math:`l_x \times l_x` matrix denoting the ``Attention Mask`` to be used by the 
                Multi-headed Self-Attention layer. Each element of the matrix is either 0 or 1.
            
        Returns:
            :math:`d_e \times l_x` matrix containing the result of applyng this Decoder block.
        """

        X_deXlx = X
        Mask_lxXlx = Mask_sa

        X_deXlx = jax.vmap(\
                lambda z_de: self.layer_norm1(e=z_de),\
                in_axes=(1), out_axes=(1)\
            )(X_deXlx)
        X_deXlx = X_deXlx + self.mhsa(X=X_deXlx, Mask=Mask_lxXlx)
        X_deXlx = jax.vmap(\
            lambda z_de: self.layer_norm2(e=z_de),\
            in_axes=(1), out_axes=(1)\
        )(X_deXlx)
        X_deXlx = X_deXlx + self.Wmlp2_deXdmlp @ self.act_mlp1(\
            self.Wmlp1_dmlpXde@X_deXlx + self.bmlp1_dmlp\
        ) + self.bmlp2_de
        return X_deXlx
##END_CLASS


class DTransformer(nnx.Module):
    r"""Class encapsulating the Decoder-only Transformer described
    the `Algorithm 10` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)

    Typically used in generative language modeling tasks, as in GPT.
    """

    def __init__(self,\
        rngs : nnx.Rngs,\
        l_max : int, N_v : int,\
        L_dec : int, d_e : int, \
        #Decoder Layer Arguments:
        h_sa_dec : int,\
        d_attn_sa_dec : int, d_mid_sa_dec : int,\
        d_mlp_dec : int,\
        use_bias_q_sa_dec=False, use_bias_k_sa_dec=False, use_bias_v_sa_dec=False, use_bias_o_sa_dec=False,\
        use_bias_mlp1_dec=False, use_bias_mlp2_dec=False,\
        act_mlp1_dec : callable = nnx.gelu,\
        matrix_softmax_dec : MatrixSoftmax_t = partial(nnx.softmax, axis=0),\
        param_init_dec = default_param_init,\
        #Final Layer:
        matrix_softmax_f : MatrixSoftmax_t = partial(nnx.softmax, axis=0),\
        #All other params:
        param_dtype=jnp.float32,\
        param_init = default_param_init,\
    ):
        r"""Initialize the EDTransformer. 
        Arguments are self-explanatory.
        """

        def _init_params(rngs, shape):
            return nnx.Param(param_init(rngs.params(), shape, param_dtype))

        self.We_deXNv   = _init_params(rngs, shape=(d_e, N_v))
        self.Wp_deXlmax = _init_params(rngs, shape=(d_e, l_max))
        self.Wu_NvXde   = _init_params(rngs, shape=(N_v, d_e)) ## is set to the transpose of We_deXNv by many.
        
        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_decoder(prng_key):
            return _Decoder(
                h_sa=h_sa_dec,\
                d_e=d_e,\
                d_mlp=d_mlp_dec,\
                d_attn_sa=d_attn_sa_dec,\
                d_mid_sa=d_mid_sa_dec,\
                rngs=nnx.Rngs(prng_key),\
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
            
        self.decoder_blocks = create_decoder(rngs.params(L_dec))

        self.layer_norm_f = LayerNorm(\
            d_e=d_e,\
            rngs=rngs,\
            param_dtype=param_dtype,\
            param_init=param_init,\
        )

        self.matrix_softmax_f = matrix_softmax_f
        return

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None), out_axes=nnx.Carry)
    def decoder_fwd_pass(\
        decoder : _Decoder,\
        X : Sequence_t,\
        Mask : AttentionMask_t,\
    ):
        X = decoder(X=X, Mask_sa=Mask)
        return X

    def __call__(self,\
        x_tokids : jax.Array,\
        Mask : AttentionMask_t,\
    ):
        return self.forward(\
            x_tokids=x_tokids,\
            Mask=Mask,\
        )

    def forward(self,\
        x_tokids : jax.Array,\
        Mask : AttentionMask_t,\
    ):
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
                A :math:`lx \times lx`matrix denoting the Attention Mask to be used
                in the Multi-Headed Self-Attention layer in the Decoder blocks.

        Returns:
            A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing the 
            conditional probabilities derived from the primary and context sequences, with the
            t-th column having the following interpretation:

            ..math::
                
                P[:, t] = P_{\theta}(x[t+1] | x[1:t]) \in (0,1)^{Nv}

            where "x" is "x_tokids", and :math:`\theta` denotes
            all the learnable parameters of this DTransformer model.
        """

        lx = x_tokids.shape[0]
        X_lxXde = jax.vmap(\
            lambda x, t: self.We_deXNv[:, x] + self.Wp_deXlmax[:, t],\
            in_axes=(0), out_axes=(0)\
        )(x_tokids, jnp.arange(lx))
        X_deXlx = X_lxXde.T
        X_deXlx = DTransformer.decoder_fwd_pass(\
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
##END_CLASS