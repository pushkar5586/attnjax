r"""Class encapsulating the Encoder-Only Transformer described
the `Algorithm 9` presented in the following paper:
    
    Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
    (https://arxiv.org/pdf/2207.09238)

This transformer architecture is usually used in Language modeling tasks, for example BERT.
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

from ..core.types import (\
    Sequence_t,\
    AttentionMask_t,\
    MatrixSoftmax_t,\
    Zero,\
)

default_param_init = jax.nn.initializers.lecun_normal()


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
        rngs : nnx.Rngs,\
        use_bias_q=False, use_bias_k=False, use_bias_v=False, use_bias_o=False,\
        use_bias_mlp1=False, use_bias_mlp2=False,\
        act_mlp1 : callable = nnx.relu,\
        param_dtype=jnp.float32,\
        matrix_softmax : MatrixSoftmax_t = partial(nnx.softmax, axis=0),\
        param_init = default_param_init,\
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
            rngs:
                (nnx.Rngs) is an nnx PRNG generator object. It should contain a stream named `params`.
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

        self.mhsa = MultiHeadedSelfAttention(\
            h=h,\
            d_x=d_e, d_attn=d_attn, d_mid=d_mid,\
            d_out=d_e,\
            rngs=rngs,\
            use_bias_q=use_bias_q, use_bias_k=use_bias_k, use_bias_v=use_bias_v, use_bias_o=use_bias_o,\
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
        
        self.Wmlp1_dmlpXde = _init_params(rngs, shape=(self.dmlp, self.de))
        self.bmlp1_dmlp    = _init_params(rngs, shape=(self.dmlp,)) if self.use_bias_mlp1\
                                else Zero(shape=(self.dmlp,), dtype=param_dtype)
        self.act_mlp1      = act_mlp1

        self.Wmlp2_deXdmlp = _init_params(rngs, shape=(self.de, self.dmlp))
        self.bmlp2_de      = _init_params(rngs, shape=(self.de,)) if self.use_bias_mlp1\
                                else Zero(shape=(self.de,), dtype=param_dtype)
        
        return

    def __call__(self,\
        Z : Sequence_t,\
        Mask : AttentionMask_t,\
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


class ETransformer(nnx.Module):
    r"""Class encapsulating the Encoder-only Transformer described
    the `Algorithm 9` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)

    Typically used in language modeling tasks, as in BERT.
    """

    def __init__(self,\
        rngs : nnx.Rngs,\
        l_max : int, N_v : int,\
        L_enc : int, d_e : int, d_f : int,\
        #Encoder Layer Arguments:
        h_enc : int,\
        d_attn_enc : int, d_mid_enc : int, d_mlp_enc : int,\
        use_bias_q_enc=False, use_bias_k_enc=False, use_bias_v_enc=False, use_bias_o_enc=False,\
        use_bias_mlp1_enc=False, use_bias_mlp2_enc=False,\
        act_mlp1_enc : callable = nnx.gelu,\
        matrix_softmax_enc : MatrixSoftmax_t = partial(nnx.softmax, axis=0),\
        param_init_enc = default_param_init,\
        #Final Layer:
        use_bias_f=False,\
        act_mlp_f : callable = nnx.gelu,\
        matrix_softmax_f : MatrixSoftmax_t = partial(nnx.softmax, axis=0),\
        #All other params:
        param_dtype=jnp.float32,\
        param_init = default_param_init,\
    ):
        r"""Initialize the ETransformer.
        Arguments are self-explanatory.
        """

        def _init_params(rngs, shape):
            return nnx.Param(param_init(rngs.params(), shape, param_dtype))

        self.We_deXNv   = _init_params(rngs, shape=(d_e, N_v))
        self.Wp_deXlmax = _init_params(rngs, shape=(d_e, l_max))
        self.Wu_NvXdf   = _init_params(rngs, shape=(N_v, d_f))

        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_encoder(prng_key):
            return _Encoder(
                h=h_enc,\
                d_e=d_e,\
                d_mlp=d_mlp_enc,\
                d_attn=d_attn_enc,\
                d_mid=d_mid_enc,\
                rngs=nnx.Rngs(prng_key),\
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

        self.encoder_blocks = create_encoder(rngs.params(L_enc))

        self.Wf_dfXde = _init_params(rngs, shape=(d_f, d_e))
        self.bf_df    = _init_params(rngs, shape=(d_f,)) if use_bias_f\
                            else Zero(shape=(d_f,), dtype=param_dtype)
        self.act_mlp_f = act_mlp_f

        self.layer_norm_f = LayerNorm(\
            d_e=d_f,\
            rngs=rngs,\
            param_dtype=param_dtype,\
            param_init=param_init,\
        )

        self.matrix_softmax_f = matrix_softmax_f
        return

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None), out_axes=nnx.Carry)
    def encoder_fwd_pass(\
        encoder : _Encoder,\
        Z : Sequence_t,\
        Mask : AttentionMask_t,\
    ):
        Z = encoder(Z=Z, Mask=Mask)
        return Z

    def __call__(self,\
        x_tokids : jax.Array,\
        Mask_enc : AttentionMask_t,\
    ):
        return self.forward(\
            x_tokids=x_tokids,\
            Mask_enc=Mask_enc,\
        )

    def forward(self,\
        x_tokids : jax.Array,\
        Mask_enc : AttentionMask_t,\
    ):
        r"""Forward pass of the ETransformer as described in steps 1-12 of ``Algorithm 9``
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
            
            Mask_enc:
                A :math:`lz \times lz`matrix denoting the Attention Mask to be used
                in the Multi-Headed Self-Attention layer in the Encoder blocks.

        Returns:
            A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing a
            distribution over the vocabulary.
            More becomes clear about the nature of this probability distribution
            after looking at the Algorithm 11 of the aforementioned paper.
        """

        lx = x_tokids.shape[0]
        X_lxXde = jax.vmap(\
            lambda x, t: self.We_deXNv[:, x] + self.Wp_deXlmax[:, t],\
            in_axes=(0), out_axes=(0)\
        )(x_tokids, jnp.arange(lx))
        X_deXlx = X_lxXde.T

        X_deXlx = ETransformer.encoder_fwd_pass(\
            encoder=self.encoder_blocks,\
            Z=X_deXlx,\
            Mask=Mask_enc\
        )

        X_dfXlx = self.act_mlp_f(self.Wf_dfXde@X_deXlx + self.bf_df)
        X_dfXlx = jax.vmap(\
            lambda X_df: self.layer_norm1(e=X_df),\
            in_axes=(1), out_axes=(1)\
        )(X_dfXlx)

        P_NvXlx = self.matrix_softmax_f(self.Wu_NvXde @ X_dfXlx)
        return P_NvXlx
##END_CLASS