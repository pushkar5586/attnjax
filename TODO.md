# TODO

* **Data buffers** for loading sequences with uneven lengths: While we store them with padding, we also store their start and end offsets in the buffer (holding the actual sequence -- without the padding). We then write the Transformer logic to do its processing over a given `(buffer, start_index, end_index)`.

* A **better KV Cache design** would have preallocated buffer (of some max size) and maintain a `[start_index, end_index]` pair denoting the valid range in it that contains the cached keys and values to work with. This range is then also passed to `Mask.apply()` (recall our abstraction for Attention Masks) to apply the masking to the appropriate range (i.e., we set everything outside this range to `-1*jnp.inf` in the input attention scores' matrix so that the softmax computes an attention weight of `0` for the values outside the valid range in our KV cache). *Note*: We can't just init the key and value buffers to empty arrays (as it the case right now), but will have to fill them with non-empty values (perhaps `-jnp.inf`?).

* ~~KV Cache support in `Attention` (in `attnjax/core/sa.py`).~~

* ~~`infer()` and KV Cache support in `EDTransformer` (in `attnjax/transformers/edtransformer.py`).~~

* ~~Read the full code for `DTransformer` to catch logical mistakes.~~

* ~~Read the full code for `EDTransformer` to catch logical mistakes.~~

* ~~Read the full code for `ETransformer` to catch logical mistakes.~~

* ~~Test the `DTransformer` code (what to compare its output with?).~~

* Begin training a `DTransformer` model on simple arithmetic expressions. (No need to have `NanoGPT`.)

* **Dropout**: Support for dropout in your two Attention blocks and any of the transformer models.

* **Transformer API Cleanup**: Define a Transformer abstract class (based on your experience of writing the 3 canonical trasformer implementations) that all current and future transformer implementations could follow.


<br>
<br>
<br>



# Read and Test 

`core/`

| File              | Read     | Tested |
| --------          | -------- | -------- |
| tensorbuf.py      | Yes      | Yes     |
| kv_cache.py       | Yes      | n/a  (abstract class)  |
| layer_norm.py     | Yes      | Yes      |
| mask.py           | Yes      | Yes      |
| types.py          | Yes      | Yes      |
| sa.py             | Yes      | Yes      |
| mha.py            | Yes      | Yes      |




<br>

`utils/`

| File              | Read     | Tested |
| --------          | -------- | -------- |
| samplers.py       | Yes      | Yes      |

<br>

`transformers/`

| File              | Read     | Tested |
| --------          | -------- | -------- |
| dtransformer.py   | Yes      | Yes   |
| etransformer.py   | Yes      | Yes   |
| edtransformer.py  | Yes      | Yes   |






