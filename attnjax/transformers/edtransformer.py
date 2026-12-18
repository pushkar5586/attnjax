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
        param_dtype=jnp.float32,\
        matrix_softmax : MatrixSoftmax_t = partial(nnx.softmax, axis=1),\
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
        self.act_mlp1      = nnx.relu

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


class _Decoder(nnx.Module):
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
        rngs : nnx.Rngs,\
        use_bias_q_sa=False, use_bias_k_sa=False, use_bias_v_sa=False, use_bias_o_sa=False,\
        use_bias_q_ca=False, use_bias_k_ca=False, use_bias_v_ca=False, use_bias_o_ca=False,\
        use_bias_mlp1=False, use_bias_mlp2=False,\
        param_dtype=jnp.float32,\
        matrix_softmax : MatrixSoftmax_t = partial(nnx.softmax, axis=1),\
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

        self.layer_norm3 = LayerNorm(\
            d_e=d_e,\
            rngs=rngs,\
            param_dtype=param_dtype,\
            param_init=param_init,\
        )

        self.mhca = MultiHeadedCrossAttention(\
            h=h_ca,\
            d_x=d_e, d_z=d_e, d_attn=d_attn_ca, d_mid=d_mid_ca,\
            d_out=d_e,\
            rngs=rngs,\
            use_bias_q=use_bias_q_ca,\
            use_bias_k=use_bias_k_ca,\
            use_bias_v=use_bias_v_ca,\
            use_bias_o=use_bias_o_ca,\
            param_dtype=param_dtype,\
            matrix_softmax=matrix_softmax,\
            param_init=param_init,\
        )

        def _init_params(rngs, shape):
            return nnx.Param(param_init(rngs.params(), shape, param_dtype))
        
        self.Wmlp1_dmlpXde = _init_params(rngs, shape=(d_mlp, d_e))
        self.bmlp1_dmlp = _init_params(rngs, shape=(d_mlp,)) if use_bias_mlp1\
                            else Zero(shape=(d_mlp,), dtype=param_dtype)
        self.act_mlp1 = nnx.relu

        self.Wmlp2_deXdmlp = _init_params(rngs, shape=(d_e, d_mlp))
        self.bmlp2_de = _init_params(rngs, shape=(d_e,)) if use_bias_mlp2\
                           else Zero(shape=(d_e,), dtype=param_dtype)
        
        return

    def __call__(self,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask_sa : AttentionMask_t,\
        Mask_ca : AttentionMask_t,\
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
            
            Mask_sa:
                A :math:`l_z \times l_x` matrix denoting the ``Attention Mask`` to be used by the 
                Multi-headed Cross-Attention layer. Each element of the matrix is either 0 or 1.
        
        Returns:
            :math:`d_e \times l_x` matrix containing the result of applyng this Decoder block.
        """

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
##END_CLASS


class EDTransformer(nnx.Module):
    r"""Class encapsulating the Encoder-Decoder Transformer described
    the `Algorithm 8` presented in the following paper:
        
        Formal Algorithms for Transformers by Mary Phuong, Marcus Hutter
        (https://arxiv.org/pdf/2207.09238)
    """

    def __init__(self,\
        rngs : nnx.Rngs,\
        l_max : int, N_v : int,\
        L_enc : int, L_dec : int, d_e : int, \
        #Encoder Layer Arguments:
        h_enc : int,\
        d_attn_enc : int, d_mid_enc : int, d_mlp_enc : int,\
        use_bias_q_enc=False, use_bias_k_enc=False, use_bias_v_enc=False, use_bias_o_enc=False,\
        use_bias_mlp1_enc=False, use_bias_mlp2_enc=False,\
        param_dtype=jnp.float32,\
        matrix_softmax_enc : MatrixSoftmax_t = partial(nnx.softmax, axis=1),\
        param_init_enc = default_param_init,\
        #Decoder Layer Arguments:
        h_sa_dec : int = 2, h_ca_dec : int = 2,\
        d_attn_sa_dec : int = 10, d_mid_sa_dec : int = 10,\
        d_attn_ca_dec : int = 10, d_mid_ca_dec : int = 10,\
        d_mlp_dec : int = 2,\
        use_bias_q_sa_dec=False, use_bias_k_sa_dec=False, use_bias_v_sa_dec=False, use_bias_o_sa_dec=False,\
        use_bias_q_ca_dec=False, use_bias_k_ca_dec=False, use_bias_v_ca_dec=False, use_bias_o_ca_dec=False,\
        use_bias_mlp1_dec=False, use_bias_mlp2_dec=False,\
        matrix_softmax_dec : MatrixSoftmax_t = partial(nnx.softmax, axis=1),\
        param_init_dec = default_param_init,\
        #All other params:
        param_init = default_param_init,\
    ):
        r"""
        """

        def _init_params(rngs, shape):
            return nnx.Param(param_init(rngs.params(), shape, param_dtype))

        self.We_deXNv   = _init_params(rngs, shape=(d_e, N_v))
        self.Wp_deXlmax = _init_params(rngs, shape=(d_e, l_max))
        self.Wu_NvXde   = _init_params(rngs, shape=(N_v, d_e)) ## is set to the transpose of We_deXNv by many.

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
                param_dtype=param_dtype,\
                matrix_softmax=matrix_softmax_enc,\
                param_init=param_init_enc,\
            )
        
        @nnx.vmap(in_axes=(0), out_axes=(0))
        def create_decoder(prng_key):
            return _Decoder(
                h_sa=h_sa_dec,\
                h_ca=h_ca_dec,\
                d_e=d_e,\
                d_mlp=d_mlp_dec,\
                d_attn_sa=d_attn_sa_dec,\
                d_attn_ca=d_attn_ca_dec,\
                d_mid_sa=d_mid_sa_dec,\
                d_mid_ca=d_mid_ca_dec,\
                rngs=nnx.Rngs(prng_key),\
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
                param_dtype=param_dtype,\
                matrix_softmax=matrix_softmax_dec,\
                param_init=param_init_dec,\
            )
            

        self.encoder_blocks = create_encoder(rngs.params(L_enc))
        self.decoder_blocks = create_encoder(rngs.params(L_dec))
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

    @staticmethod
    @nnx.scan(in_axes=(0, nnx.Carry, None, None, None), out_axes=nnx.Carry)
    def decoder_fwd_pass(\
        decoder : _Decoder,\
        X : Sequence_t,\
        Z : Sequence_t,\
        Mask_sa : AttentionMask_t,\
        Mask_ca: AttentionMask_t,\
    ):
        X = decoder(X=X, Z=Z, Mask_sa=Mask_sa, Mask_ca=Mask_ca)
        return X


    def __call__(self, x_tokids : jax.Array, z_tokids : jax.Array):
        return self.forward(x_tokids=x_tokids, z_tokids=z_tokids)

    def forward(self,\
        x_tokids : jax.Array,\
        z_tokids : jax.Array,\
        Mask_enc : AttentionMask_t,\
        Mask_dec_sa : AttentionMask_t,\
        Mask_dec_ca : AttentionMask_t,\
    ):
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
            
            Mask_dec_sa:
                A :math:`lz \times lx`matrix denoting the Attention Mask to be used
                in the Multi-Headed Cross-Attention layer in the Decoder blocks.

        Returns:
            A matrix P of shape :math:`Nv \times lx \in (0,1)^{Nv \times lx}` representing the 
            conditional probabilities derived from the primary and context sequences, with the
            t-th column having the following interpretation:

            ..math::
                
                P[:, t] = P_{\theta}(x[t+1] | x[1:t], z) \in (0,1)^{Nv}

            where "x" is "x_tokids" and "z" is "z_tokids"; and :math:`\theta` denotes
            all the learnable parameters of this EDTransformer model.
        """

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
        
        P_deXlx = self.matrix_softmax_f(self.Wu_NvXde @ X_deXlx)
        return P_deXlx
##END_CLASS