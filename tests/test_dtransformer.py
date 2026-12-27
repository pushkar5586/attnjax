import os
device_type = 'cpu'

if device_type == "cpu":
    logical_cores = os.cpu_count()
    n_devices = logical_cores

    os.environ["XLA_FLAGS"] = ("--xla_force_host_platform_device_count=%d" % n_devices)
    import jax
    import jax.extend.backend as jax_backend
    jax.config.update("jax_platforms", "cpu")
else:
    import jax
    import jax.extend.backend as jax_backend
    # In 0.10.0, 'cuda' is the preferred string over 'gpu'
    jax.config.update("jax_platforms", "cuda,cpu")
    

import sys
sys.path.append("/home/pushkar/modeling/attnjax/")

import numpy as np
import jax.numpy as jnp
from flax import nnx

from functools import partial

from time import time

from pprint import pprint


from attnjax.transformers.dtransformer import DTransformer, _Decoder
from attnjax.core.mask import CausalSequenceAttentionMask


d_z = 25
d_attn = 5
d_out = 5
N_v=500

seed = 1

b4=time()
dtransformer = DTransformer(
    jax_prng_key=jax.random.key(seed=seed),\
    l_max=10000,\
    N_v=N_v,\
    L_dec=2,\
    d_e=5, \
    #Decoder Layer Arguments:
    h_sa_dec=2,\
    d_attn_sa_dec=d_attn,\
    d_mid_sa_dec=d_attn,\
    d_mlp_dec=3,\
)
after=time()
print("time to create the object: ", str(after-b4))
print("size of the transformer: ", str(sys.getsizeof(dtransformer)))



decoder = _Decoder(
    id=1,\
    h_sa=2,\
    d_e=5,\
    d_mlp=3,\
    d_attn_sa=d_attn,\
    d_mid_sa=d_attn,\
    jax_prng_key=jax.random.key(seed=seed),\
)


L = 500
x_tokids = jnp.arange(L)
camask = CausalSequenceAttentionMask(infer=False)


if False:
    b4=time()
    lx = x_tokids.shape[0]
    X_lxXde = jax.vmap(\
        lambda x, t: dtransformer.We_deXNv[:, x] + dtransformer.Wp_deXlmax[:, t],\
        in_axes=(0), out_axes=(0)\
    )(x_tokids, jnp.arange(lx))
    X_deXlx = X_lxXde.T
    jax.block_until_ready(X_deXlx)
    after=time()
    print('encoding tokens took: ', str(after-b4))

    b4=time()
    res = decoder(X=X_deXlx, Mask=camask)
    jax.block_until_ready(res)
    after=time()
    print('decoder fwd pass took: ', str(after-b4))


if False:
    #forward pass:
    t1 = time()
    if 0:
        time_list = []
        for _ in range(10):
            b4=time()
            P_NvXlx = dtransformer.forward(x_tokids=x_tokids, Mask=camask)
            after=time()
            time_list.append(after-b4)
            print(str(after-b4))
        print("mean forward pass: ", np.array(time_list).mean())
    elif 1:
        lx = 100
        def body_fn(carry, i):
            dtransformer, x_tokids, camask = carry
            x_tokids = jax.random.randint(jax.random.key(i), shape=(lx,), minval=1, maxval=500, dtype=jnp.int32)
            P_NvXlx = dtransformer.forward(x_tokids=x_tokids, Mask=camask)
            return carry, (P_NvXlx.shape, jnp.sum(P_NvXlx))

        a, b = jax.lax.scan(body_fn, init=(dtransformer, x_tokids, camask), xs=jnp.arange(1000))
        jax.block_until_ready(a)
        jax.block_until_ready(b)
        print(b[1].shape)
    else:
        lx = 100
        x_NXtokids = jax.random.randint(jax.random.key(0), shape=(1000,lx), minval=1, maxval=500, dtype=jnp.int32)
        @nnx.vmap(in_axes=(None, 0, None), out_axes=(0))
        def batched_forward(model, x_tokids, Mask):
            P = model.forward(x_tokids=x_tokids, Mask=Mask)
            return jnp.mean(P)
        ret = batched_forward(dtransformer, x_NXtokids, camask)
        jax.block_until_ready(ret)
        print('done')
    #END_IF
    #   
    t2 = time()

    print('testing took: ', str(t2-t1))
    exit(0)


if False:
    lst = []
    for _ in range(1):
        b4=time()
        output_seq = DTransformer.infer(\
                transformer=dtransformer,\
                jax_prng_key=jax.random.key(2),\
                prompt_x_tokids=jnp.array([1,2,3,4]),\
                l_gen_max=10000,\
                eos_token_id=1000,\
                Mask=camask.set_infer_mode(infer=True),\
                tau=1,\
                #_test_infer_impl=True,\
                #_test_x_tokids=jnp.arange(50),\
            )
        #jax.block_until_ready(output_seq)
        after=time()
        lst.append(after-b4)
        print('time elapsed: ', str(after-b4))
    print("time elapsed: ", np.array(lst).mean())
    print("output_seq.shape: ", output_seq.shape)




if True:
    import optax

    # Initialize parameters of the model.
    param_model = nnx.clone(dtransformer)

    # 1. Initialize parameters of the optimizer.
    start_learning_rate = 1e-3
    base_optimizer = optax.adam(start_learning_rate)
    optimizer = nnx.Optimizer(param_model, base_optimizer, wrt=nnx.Param)

    N = 1000
    lx = 10
    prompt_x_tokids = jnp.arange(start=250, stop=255)
    if False:
        x_tokids_Nxlx = jax.random.randint(jax.random.key(10), shape=(N, lx), minval=0, maxval=N_v)
    else:
        import numpy as np
        is_subarray = lambda x, y: (
            len(x) <= len(y)
            and np.any(np.all(np.lib.stride_tricks.sliding_window_view(y, len(x)) == x, axis=1))
        )
        lst = []
        for i in range(N):
            start_int = np.random.randint(low=0, high=N_v-lx, size=1)
            start_int = start_int[0]
            x = jnp.arange(start=start_int, stop=start_int+lx)
            if is_subarray(prompt_x_tokids, x):
                #print(x)
                continue
            else:
                lst.append(x[None, :])
        x_tokids_Nxlx = jnp.concatenate(lst, axis=0)
        print(x_tokids_Nxlx.shape)
        #print(x_tokids_Nxlx[:5,:])
        #exit(0)

    b4=time()
    trained_model, losses_ExN = DTransformer.train(
        model=param_model,\
        optimizer=optimizer,\
        x_tokids_Nxlx=x_tokids_Nxlx,\
        Mask=camask,\
        n_epochs=200,\
    )
    jax.block_until_ready(trained_model)
    after=time()
    print("training took: ", str(after-b4))

    print(losses_ExN.shape)
    import pandas as pd
    ax = pd.DataFrame(jnp.ravel(losses_ExN)).plot()
    fig = ax.get_figure()
    fig.savefig('fig.png', dpi=300)


    
    untrained_output_seq = DTransformer.infer(\
        transformer=dtransformer,\
        jax_prng_key=jax.random.key(2),\
        prompt_x_tokids=prompt_x_tokids,\
        l_gen_max=5,\
        eos_token_id=1000,\
        Mask=camask.set_infer_mode(infer=True),\
        tau=1,\
    )
    trained_output_seq = DTransformer.infer(\
        transformer=trained_model,\
        jax_prng_key=jax.random.key(2),\
        prompt_x_tokids=prompt_x_tokids,\
        l_gen_max=5,\
        eos_token_id=1000,\
        Mask=camask.set_infer_mode(infer=True),\
        tau=1,\
    )
    trained_output_seq_longer = DTransformer.infer(\
            transformer=trained_model,\
            jax_prng_key=jax.random.key(2),\
            prompt_x_tokids=prompt_x_tokids,\
            l_gen_max=10,\
            eos_token_id=1000,\
            Mask=camask.set_infer_mode(infer=True),\
            tau=1,\
        )
    print('prompt: ', prompt_x_tokids)
    print('response (untrained): ', untrained_output_seq)
    print('response (trained): ', trained_output_seq)
    print('response (trained) longer: ', trained_output_seq_longer)