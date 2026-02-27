"""Rotary Position Embeddings (RoPE).

Mirrors nanovllm/layers/rotary_embedding.py.
The cos/sin cache is pre-computed as a torch tensor during __init__.
"""

from python import Python, PythonObject


fn _py_list2(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Build a Python list [a, b] for use with torch.cat / torch.stack."""
    var lst = Python.evaluate("[]")
    _ = lst.append(a)
    _ = lst.append(b)
    return lst


struct RotaryEmbedding(Copyable, Movable):
    """Pre-computes and caches cos/sin tables for RoPE.

    The cache has shape [max_position_embeddings, 1, rotary_dim] where the
    last dimension is [cos_half | sin_half] concatenated.
    """

    var cos_sin_cache: PythonObject
    """Cached cos+sin table, shape [max_pos, 1, rotary_dim], on device."""

    fn __init__(
        out self,
        head_size: Int,
        rotary_dim: Int,
        max_position_embeddings: Int,
        base: Float64,
        device: String,
    ) raises:
        """Pre-compute and cache RoPE cos/sin values.

        Args:
            head_size: Attention head dimension (must equal rotary_dim).
            rotary_dim: Dimension to apply rotation to (== head_size for Qwen3).
            max_position_embeddings: Maximum sequence length to cache.
            base: RoPE base frequency (theta).
            device: Torch device string.
        """
        var torch = Python.import_module("torch")

        # inv_freq: [rotary_dim // 2]
        var exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float64)
        var inv_freq = torch.pow(
            Python.evaluate(String(base)), exponents.__div__(rotary_dim)
        ).__pow__(-1).float()

        # t: [max_position_embeddings]
        var t = torch.arange(max_position_embeddings, dtype=torch.float32)

        # freqs: [max_pos, rotary_dim // 2]  via outer product
        var freqs = torch.outer(t, inv_freq)

        # cos, sin each [max_pos, rotary_dim // 2]
        var cos_half = freqs.cos()
        var sin_half = freqs.sin()

        # cos_sin_cache: [max_pos, 1, rotary_dim]
        self.cos_sin_cache = (
            torch.cat(_py_list2(cos_half, sin_half), dim=-1)
            .unsqueeze(1)
            .to(device)
        )

    fn forward(
        self,
        positions: PythonObject,
        query: PythonObject,
        key: PythonObject,
    ) raises -> Tuple[PythonObject, PythonObject]:
        """Apply RoPE to query and key tensors.

        Args:
            positions: 1-D int64 tensor of token position indices.
            query: Shape [total_tokens, num_heads, head_dim].
            key: Shape [total_tokens, num_kv_heads, head_dim].

        Returns:
            (rotated_query, rotated_key) with the same shapes and dtypes.
        """
        var torch = Python.import_module("torch")

        # cos_sin: [total_tokens, 1, rotary_dim]
        var cos_sin = self.cos_sin_cache[positions]
        var split = torch.chunk(cos_sin, 2, -1)
        var cos = split[0]  # [total_tokens, 1, rotary_dim // 2]
        var sin = split[1]

        var q_rot = _apply_rope(torch, query, cos, sin)
        var k_rot = _apply_rope(torch, key, cos, sin)

        return Tuple(q_rot, k_rot)


fn _apply_rope(
    torch: PythonObject,
    x: PythonObject,
    cos: PythonObject,
    sin: PythonObject,
) raises -> PythonObject:
    """Rotate x using cos and sin tables (broadcasts over heads)."""
    var dtype = x.dtype
    var xf = x.float()
    var chunks = torch.chunk(xf, 2, -1)
    var x1 = chunks[0]
    var x2 = chunks[1]
    var y1 = x1.__mul__(cos).__sub__(x2.__mul__(sin))
    var y2 = x2.__mul__(cos).__add__(x1.__mul__(sin))
    return torch.cat(_py_list2(y1, y2), dim=-1).to(dtype)
