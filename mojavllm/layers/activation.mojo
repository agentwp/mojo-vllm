"""Activation functions.

Mirrors nanovllm/layers/activation.py.
"""

from python import Python, PythonObject


fn silu_and_mul(x: PythonObject) raises -> PythonObject:
    """Gated SiLU activation: split `x` in half along last dim, apply silu to
    the first half and multiply element-wise with the second half.

    Equivalent to: silu(x[..., :half]) * x[..., half:]

    Args:
        x: Input tensor, last dimension must be even.

    Returns:
        Output tensor with last dimension halved.
    """
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")
    var chunks = torch.chunk(x, 2, -1)
    return F.silu(chunks[0]).__mul__(chunks[1])
