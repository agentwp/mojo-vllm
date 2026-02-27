"""Utilities for bridging Mojo Lists and Python torch tensors.

Provides helpers used by ModelRunner to convert Mojo-native scheduling
data structures into torch tensors that can be fed to layer forward methods.
"""

from python import Python, PythonObject


fn _torch_dtype(torch: PythonObject, dtype_str: String) raises -> PythonObject:
    """Resolve a "torch.TYPE" string to an actual torch dtype object.

    Args:
        torch: The imported torch module.
        dtype_str: e.g. "torch.int64", "torch.int32", "torch.float32".

    Returns:
        The corresponding torch dtype attribute.
    """
    var builtins = Python.import_module("builtins")
    # Split "torch.int32" → ["torch", "int32"]; use part after the dot.
    var parts = dtype_str.split(".")
    return builtins.getattr(torch, parts[1])


fn list_to_torch(values: List[Int], dtype_str: String, device: String) raises -> PythonObject:
    """Convert a Mojo List[Int] to a 1-D torch tensor on `device`.

    Args:
        values: The integer values.
        dtype_str: PyTorch dtype name, e.g. "torch.int64", "torch.int32".
        device: Target device string, e.g. "mps", "cpu".

    Returns:
        A 1-D torch.Tensor.
    """
    var torch = Python.import_module("torch")
    var py_list = Python.evaluate("[]")
    for i in range(len(values)):
        _ = py_list.append(values[i])
    return torch.tensor(py_list, dtype=_torch_dtype(torch, dtype_str), device=device)


fn list2d_to_torch(
    rows: List[List[Int]], dtype_str: String, device: String
) raises -> PythonObject:
    """Convert a List[List[Int]] (ragged or padded) to a 2-D torch tensor.

    Args:
        rows: Outer list = batch dimension; inner lists must have equal length.
        dtype_str: PyTorch dtype name.
        device: Target device string.

    Returns:
        A 2-D torch.Tensor of shape [len(rows), len(rows[0])].
    """
    var torch = Python.import_module("torch")
    var outer = Python.evaluate("[]")
    for i in range(len(rows)):
        var inner = Python.evaluate("[]")
        for j in range(len(rows[i])):
            _ = inner.append(rows[i][j])
        _ = outer.append(inner)
    return torch.tensor(outer, dtype=_torch_dtype(torch, dtype_str), device=device)


fn torch_to_list(tensor: PythonObject) raises -> List[Int]:
    """Convert a 1-D torch tensor of integers to a Mojo List[Int].

    Args:
        tensor: A 1-D torch.Tensor (any integer or long dtype).

    Returns:
        A Mojo List[Int] with the tensor values.
    """
    var result = List[Int]()
    var t = tensor.tolist()
    var n = len(t)
    for i in range(n):
        result.append(Int(py=t[i]))
    return result^
