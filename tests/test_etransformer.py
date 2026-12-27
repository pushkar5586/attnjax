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


from attnjax.transformers.etransformer import ETransformer
from attnjax.core.mask import CausalSequenceAttentionMask, FullAttentionMask


d_z = 25
d_attn = 5
d_out = 5
N_v=500
l_max = 10000

seed = 1

b4=time()
etransformer = ETransformer(
    jax_prng_key=jax.random.key(seed),\
    l_max=l_max,\
    N_v=N_v,\
    L_enc=2,\
    d_e=3,\
    d_f=3,\
    #Encoder Layer Arguments:
    h_enc=2,\
    d_attn_enc=3,\
    d_mid_enc=3,\
    d_mlp_enc=3,\
)
after=time()
print("time to create the object: ", str(after-b4))
print("size of the transformer: ", str(sys.getsizeof(etransformer)))


L = 1000
x_tokids = jnp.arange(L)
mask = FullAttentionMask(infer=False)
camask = CausalSequenceAttentionMask(infer=False)


if False:
    #forward pass:
    t1 = time()
    if 1:
        time_list = []
        for _ in range(10):
            b4=time()
            P_NvXlx = etransformer.forward(x_tokids=x_tokids, Mask_enc=mask)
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
    #END_IF
    #   
    t2 = time()

    print('testing took: ', str(t2-t1))
    exit(0)


if True:
    import optax
    
    # Initialize parameters of the model.
    param_model = nnx.clone(etransformer)

    # 1. Initialize parameters of the optimizer.
    start_learning_rate = 1e-3
    base_optimizer = optax.adam(start_learning_rate)
    optimizer = nnx.Optimizer(param_model, base_optimizer, wrt=nnx.Param)


    N = 100
    lx = 200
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
    trained_model, losses_ExN = ETransformer.train(\
        model=etransformer,\
        optimizer=optimizer,\
        x_tokids_Nxlx=x_tokids_Nxlx,\
        Mask_enc=mask,\
        n_epochs=200,\
        p_mask=0.2,\
        jax_prng_key=jax.random.key(2),\
        mask_token_id=499,\
    )
    jax.block_until_ready(trained_model)
    after=time()
    print('time elapsed in training -> ', str(after-b4))

    print(losses_ExN.shape)
    import pandas as pd
    ax = pd.DataFrame(jnp.ravel(losses_ExN)).plot()
    fig = ax.get_figure()
    fig.savefig('fig2.png', dpi=300)

