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

import jax.numpy as jnp
from flax import nnx

from functools import partial

from time import time

from pprint import pprint


"""
from attnjax.core.layer_norm import LayerNorm

layer_norm = LayerNorm(d_e=10, param_dtype=jnp.float32)
x = jnp.arange(10)
print(x)
print(layer_norm(x))

print( (x - jnp.mean(x)) / jnp.std(x) )
"""

"""
from attnjax.core.mask import FullAttentionMask
famask = FullAttentionMask(infer=False)
pprint(famask)
famask = famask.set_infer_mode(True)
pprint(famask)
Z = jnp.arange(10).reshape(5,2)
print(Z)
print(famask.apply(S_mXn=Z[:,-1][:, None]))
"""

"""
from attnjax.core.mask import CausalSequenceAttentionMask
camask = CausalSequenceAttentionMask(infer=False)
pprint(camask)
camask = camask.set_infer_mode(False)
pprint(camask)
Z = jnp.arange(10).reshape(2,5)
print(Z)
print(camask.apply(S_mXn=Z))



exit(0)
"""

#from attnjax.utils.checks import jaxassert
#i = 9
#assert(i < 4)
#jaxassert(  cond = (lambda i: (i < 4)) (i), msg="Error")
from attnjax.core.sa import KVCacheSA, SelfAttention, CrossAttention, AttentionBase
from attnjax.core.mask import CausalSequenceAttentionMask, FullAttentionMask

seed = 1

d_x = 5
d_z = 5
d_attn = 2
d_out = 2 

sa = AttentionBase(
    d_x=d_x,\
    d_z=d_z,\
    d_attn=d_attn,\
    d_out=d_out,\
    jax_prng_key=jax.random.key(seed),\
    use_bias_q=False,\
    use_bias_k=False,\
    use_bias_v=False,\
    param_dtype=jnp.float32,\
    matrix_softmax=partial(nnx.softmax, axis=0),\
)
#pprint(sa)

if False:
    kv_cache = sa.init_kv_cache(init_buffer_size=5, max_buffer_size=10, prealloc_cache=False, is_Z_static=False)
    pprint(kv_cache)


L = 50
X = jnp.arange(L*d_x).reshape((d_x, L))
Z = jnp.arange(L*d_x).reshape((d_z, L))

is_Z_static = True

famask = FullAttentionMask(infer=False)
camask = CausalSequenceAttentionMask(infer=False)

#camask = famask

if False:
    t_list = []
    for _ in range(10):
        t1 = time()
        V_doutXL = sa(X=X, Z=Z, Mask=camask)
        t2 = time()
        t_list.append(t2-t1)
        print(str(t2-t1))
    print("mean forward pass: ", str(jnp.mean(jnp.array(t_list))))
    print(V_doutXL.shape)


print('Forward pass')
print('-----------------------------------------------')
if is_Z_static:
    V_doutXL = sa(X=X, Z=Z, Mask=camask)
else:
    V_doutXL = sa(X=X, Z=X, Mask=camask)

print("V_doutXL.shape: ", V_doutXL.shape)
print('-----------------------------------------------')



kv_cache = sa.init_kv_cache(init_buffer_size=L, max_buffer_size=L, prealloc_cache=True, is_Z_static=is_Z_static)

if False:
    if is_Z_static:
        infer_V_doutX1, kv_cache = sa(X=X[:, -1][:, None], Z=Z, Mask=camask.set_infer_mode(infer=True), kv_cache=kv_cache)
    else:
        infer_V_doutX1, kv_cache = sa(X=X[:, -1][:, None], Z=X[:, -1][:, None], Mask=camask.set_infer_mode(infer=True), kv_cache=kv_cache)
    print("infer_V_doutX1.shape: ", infer_V_doutX1.shape)



if is_Z_static:
    def body_fn(carry, inp):
        sa, kv_cache, mask, Z = carry
        X = inp
        infer_V_doutX1, kv_cache = sa(X=X[:, None], Z=Z, Mask=mask, kv_cache=kv_cache)
        return (sa, kv_cache, mask, Z), infer_V_doutX1
else:
    def body_fn(carry, inp):
        sa, kv_cache, mask, Z = carry
        X = inp
        infer_V_doutX1, kv_cache = sa(X=X[:, None], Z=X[:, None], Mask=mask, kv_cache=kv_cache)
        return (sa, kv_cache, mask, Z), infer_V_doutX1

print('Infer pass')
print('-----------------------------------------------')
if True:
    _, infer_V_LXdout = jax.lax.scan(body_fn, init=(sa, kv_cache, camask.set_infer_mode(infer=True), Z), xs=jnp.moveaxis(X, source=-1, destination=0))
    infer_V_doutXL = infer_V_LXdout.T
else:
    mask = camask.set_infer_mode(True)
    infer_V_doutXL = jnp.full_like(V_doutXL, fill_value=0.)
    for i in range(X.shape[-1]):
        #print("i = ", i)
        (sa, kv_cache, mask, Z), infer_V_doutX1 = body_fn((sa, kv_cache, mask, Z), X[..., i])
        infer_V_doutXL = infer_V_doutXL.at[...,i].set(infer_V_doutX1[:, 0])
print('-----------------------------------------------')

print("infer_V_doutXL.shape: ", infer_V_doutXL.shape)
flag = jnp.allclose(V_doutXL, infer_V_doutXL)
print("flag = ", flag)

if not flag:
    print("V_doutXL: ", V_doutXL)
    print("infer_V_doutXL: ", infer_V_doutXL)
    diff = V_doutXL - infer_V_doutXL
    print(jnp.mean(diff), jnp.std(diff), jnp.percentile(a=diff, q=jnp.array([1,5, 95, 99])))
