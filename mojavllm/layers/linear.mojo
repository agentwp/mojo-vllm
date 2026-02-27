"""Linear layer variants for tensor-parallel LLM inference.

Mirrors nanovllm/layers/linear.py.

All layers delegate matmul to torch.nn.functional.linear via Python interop.
For single-device inference (tp_size=1), column/row parallel layers are
equivalent to plain linear layers.

Weight tensors are stored as PythonObject (torch.Tensor on device).
The weight_loader pattern from the Python original is replaced by direct
assignment during model construction (see loader.mojo).

Bias is omitted: Qwen3 uses no bias in any linear layer.
"""

from python import Python, PythonObject


struct ReplicatedLinear(Copyable, Movable):
    """A plain linear layer with no tensor parallelism."""

    var weight: PythonObject
    """Weight tensor, shape [output_size, input_size]."""

    fn __init__(out self, weight: PythonObject) raises:
        self.weight = weight

    fn forward(self, x: PythonObject) raises -> PythonObject:
        var F = Python.import_module("torch.nn.functional")
        return F.linear(x, self.weight)


struct ColumnParallelLinear(Copyable, Movable):
    """Linear layer that partitions the output dimension (tp_dim=0).

    With tp_size=1 this is equivalent to ReplicatedLinear.
    """

    var weight: PythonObject

    fn __init__(out self, weight: PythonObject) raises:
        self.weight = weight

    fn forward(self, x: PythonObject) raises -> PythonObject:
        var F = Python.import_module("torch.nn.functional")
        return F.linear(x, self.weight)


struct RowParallelLinear(Copyable, Movable):
    """Linear layer that partitions the input dimension (tp_dim=1).

    With tp_size=1 this is equivalent to ReplicatedLinear.
    """

    var weight: PythonObject

    fn __init__(out self, weight: PythonObject) raises:
        self.weight = weight

    fn forward(self, x: PythonObject) raises -> PythonObject:
        var F = Python.import_module("torch.nn.functional")
        return F.linear(x, self.weight)


struct QKVParallelLinear(Copyable, Movable):
    """Packed QKV projection: [q_proj | k_proj | v_proj] fused into one weight.

    Stores a single weight of shape:
      [(num_heads + 2 * num_kv_heads) * head_size, hidden_size]

    The `split_qkv` method extracts Q, K, V slices along dim 0.
    """

    var weight: PythonObject
    """Packed weight [q_size + k_size + v_size, hidden_size]."""

    var num_heads: Int
    var num_kv_heads: Int
    var head_size: Int

    fn __init__(
        out self,
        weight: PythonObject,
        num_heads: Int,
        num_kv_heads: Int,
        head_size: Int,
    ) raises:
        self.weight = weight
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size

    fn forward(self, x: PythonObject) raises -> PythonObject:
        """Project x and return the packed [q | k | v] output."""
        var F = Python.import_module("torch.nn.functional")
        return F.linear(x, self.weight)

    fn split_qkv(
        self, qkv: PythonObject
    ) raises -> Tuple[PythonObject, PythonObject, PythonObject]:
        """Split the packed QKV output into separate Q, K, V tensors.

        Args:
            qkv: Shape [total_tokens, (num_heads + 2*num_kv_heads) * head_size].

        Returns:
            (q, k, v) each reshaped to [total_tokens, num_*_heads, head_size].
        """
        var q_size = self.num_heads * self.head_size
        var k_size = self.num_kv_heads * self.head_size

        # Use narrow for efficient no-copy slicing; -1 infers leading dimension
        var q_out = qkv.narrow(-1, 0, q_size).view(
            -1, self.num_heads, self.head_size
        )
        var k_out = qkv.narrow(-1, q_size, k_size).view(
            -1, self.num_kv_heads, self.head_size
        )
        var v_out = qkv.narrow(-1, q_size + k_size, k_size).view(
            -1, self.num_kv_heads, self.head_size
        )
        return Tuple(q_out, k_out, v_out)


struct MergedColumnParallelLinear(Copyable, Movable):
    """Multiple output projections packed into one weight (e.g. gate+up proj).

    Stores a single weight of shape [sum(output_sizes), input_size].
    For Qwen3, the two outputs (gate + up) have equal size; silu_and_mul
    performs the split internally, so output_sizes need not be stored.
    """

    var weight: PythonObject
    """Packed weight [total_output, input_size]."""

    fn __init__(
        out self,
        weight: PythonObject,
        output_sizes: List[Int],
    ) raises:
        self.weight = weight
        # output_sizes accepted for API compatibility but not stored;
        # silu_and_mul splits gate+up implicitly via chunk.

    fn forward(self, x: PythonObject) raises -> PythonObject:
        var F = Python.import_module("torch.nn.functional")
        return F.linear(x, self.weight)
