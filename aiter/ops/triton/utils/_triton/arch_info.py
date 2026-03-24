import triton

# Pre-compute arch at import time so torch.compile/dynamo does not need
# to trace into triton's HIPDriver.get_current_target(), which is marked
# as a skipped function by dynamo and causes fullgraph=True to fail.
try:
    _arch = triton.runtime.driver.active.get_current_target().arch
except Exception:
    try:
        from jax._src.lib import gpu_triton as triton_kernel_call_lib

        _arch = triton_kernel_call_lib.get_arch_details("0").split(":")[0]
    except Exception:
        _arch = None


def get_arch():
    return _arch


def is_fp4_avail():
    return get_arch() in ("gfx950")


def is_fp8_avail():
    return get_arch() in ("gfx942", "gfx950")
