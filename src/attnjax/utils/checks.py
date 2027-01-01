import jax
import inspect
import re

def _get_caller_expr():
    # Look one frame up the stack (the caller of runtime_assert)
    frame = inspect.currentframe().f_back.f_back
    info = inspect.getframeinfo(frame)
    if info.code_context:
        line = info.code_context[0].strip()
        # Extract the text inside runtime_assert(...)
        match = re.search(r"jaxassert\((.*)\)", line)
        if match:
            # Handle optional second argument (e.g., runtime_assert(x < 10, "custom msg"))
            return match.group(1).split(",")[0].strip()
    return "unknown condition"

def jaxassert(cond, msg=""):
    expr = _get_caller_expr()
    msg = f"Assertion failed: {expr}"
    def _raise_err():
        def _callback():
            raise AssertionError(msg)
        jax.debug.callback(_callback)
    
    # Only trigger the host callback if the condition is False
    jax.lax.cond(cond, lambda: None, _raise_err)
