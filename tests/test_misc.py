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



from attnjax.utils.samplers import sample_tokens


p_N = jax.nn.softmax(x=jax.random.uniform(jax.random.key(0), shape=10))
print(p_N)


key = jax.random.key(10)
dict_list = []
n_iter = 10000
for i in range(n_iter):
    key = jax.random.fold_in(key, 1)
    s = sample_tokens(jax_prng_key=key, p_N=p_N, n=1)[0]
    s = s.astype(np.int32)
    s = str(s)
    dict_list.append({'s' : s, 'i' : i})


import pandas as pd
df = pd.DataFrame(dict_list)
df = df.groupby('s').count() / n_iter
print(df)
    