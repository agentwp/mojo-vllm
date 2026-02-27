"""Paged KV cache attention.

Mirrors nanovllm/layers/attention.py.

Implements:
  - store_kvcache: scatter Q/K into paged KV cache blocks
  - _gather_kv_from_cache: gather full KV history from paged cache
  - _expand_kv: repeat KV heads to match Q heads (GQA)
  - _sdpa: scaled dot-product attention via torch
  - _prefill_attention: variable-length prefill with optional prefix cache
  - _decode_attention: per-sequence decode (full KV history)
  - Attention struct: combines the above, dispatches on InferenceContext
"""

from python import Python, PythonObject

from mojavllm.layers.context import InferenceContext


fn _py_list2(a: PythonObject, b: PythonObject) raises -> PythonObject:
    var lst = Python.evaluate("[]")
    _ = lst.append(a)
    _ = lst.append(b)
    return lst


fn store_kvcache(
    key: PythonObject,
    value: PythonObject,
    k_cache: PythonObject,
    v_cache: PythonObject,
    slot_mapping: PythonObject,
) raises:
    """Scatter key/value vectors into the paged KV cache.

    Args:
        key: [N, num_kv_heads, head_dim]
        value: [N, num_kv_heads, head_dim]
        k_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache: same shape as k_cache
        slot_mapping: [N] flat slot indices; value -1 = skip (prefix-cached)
    """
    var torch = Python.import_module("torch")

    # If no slots to fill, return early
    if Bool(py=slot_mapping.numel().__eq__(0)):
        return

    var valid = slot_mapping.__ne__(-1)
    if not Bool(py=valid.any()):
        return

    var num_kv_heads = Int(py=key.shape[1])
    var head_dim = Int(py=key.shape[2])

    var k_flat = k_cache.view(-1, num_kv_heads, head_dim)
    var v_flat = v_cache.view(-1, num_kv_heads, head_dim)
    var valid_slots = slot_mapping[valid]

    k_flat[valid_slots] = key[valid]
    v_flat[valid_slots] = value[valid]


fn _gather_kv_from_cache(
    k_cache: PythonObject,
    v_cache: PythonObject,
    block_table: PythonObject,
    seqlen: Int,
) raises -> Tuple[PythonObject, PythonObject]:
    """Gather `seqlen` tokens of K and V from the paged cache for one sequence.

    Args:
        k_cache: [num_blocks, block_size, num_kv_heads, head_dim]
        v_cache: same shape
        block_table: 1-D int32 tensor of physical block indices (-1 = unused)
        seqlen: Total number of tokens to gather

    Returns:
        (ki, vi) each [seqlen, num_kv_heads, head_dim]
    """
    var torch = Python.import_module("torch")
    var block_size = Int(py=k_cache.shape[1])

    var ki_list = Python.evaluate("[]")
    var vi_list = Python.evaluate("[]")
    var remaining = seqlen

    var num_blocks_in_table = len(block_table)
    for b in range(num_blocks_in_table):
        if remaining <= 0:
            break
        var blk_id = Int(py=block_table[b])
        if blk_id < 0:
            break
        var take = min(block_size, remaining)
        # narrow(dim, start, length) avoids Python slice syntax
        _ = ki_list.append(k_cache[blk_id].narrow(0, 0, take))
        _ = vi_list.append(v_cache[blk_id].narrow(0, 0, take))
        remaining -= take

    return Tuple(torch.cat(ki_list, dim=0), torch.cat(vi_list, dim=0))


fn _expand_kv(kv: PythonObject, num_q_heads: Int) raises -> PythonObject:
    """Expand KV heads to match Q heads for GQA (repeat_interleave)."""
    var num_kv_heads = Int(py=kv.shape[1])
    if num_kv_heads == num_q_heads:
        return kv
    var repeat_factor = num_q_heads // num_kv_heads
    return kv.repeat_interleave(repeat_factor, dim=1)


fn _sdpa(
    torch: PythonObject,
    F: PythonObject,
    q: PythonObject,
    k: PythonObject,
    v: PythonObject,
    scale: Float64,
    is_causal: Bool,
) raises -> PythonObject:
    """Scaled dot-product attention.

    Args:
        q, k, v: Shape [seqlen, num_heads, head_dim].
        scale: Attention scale factor (1/sqrt(head_dim)).
        is_causal: Apply causal mask (prefill=True, decode=False).

    Returns:
        Output [seqlen, num_heads, head_dim].
    """
    var dtype = q.dtype

    # MPS bfloat16 is supported; CPU bfloat16 requires cast to float32
    var needs_cast = Bool(py=dtype.__eq__(torch.bfloat16)) and Bool(
        py=q.device.type.__eq__("cpu")
    )
    var qc = q
    var kc = k
    var vc = v
    if needs_cast:
        qc = q.float()
        kc = k.float()
        vc = v.float()

    # SDPA expects [batch, heads, seqlen, head_dim]
    var q4 = qc.permute(1, 0, 2).unsqueeze(0)
    var k4 = kc.permute(1, 0, 2).unsqueeze(0)
    var v4 = vc.permute(1, 0, 2).unsqueeze(0)

    var o4 = F.scaled_dot_product_attention(
        q4, k4, v4, scale=scale, is_causal=is_causal
    )

    # Back to [seqlen, heads, head_dim]
    return o4.squeeze(0).permute(1, 0, 2).to(dtype)


fn _prefill_attention(
    torch: PythonObject,
    F: PythonObject,
    q: PythonObject,
    k: PythonObject,
    v: PythonObject,
    k_cache: PythonObject,
    v_cache: PythonObject,
    scale: Float64,
    cu_seqlens_q: PythonObject,
    cu_seqlens_k: PythonObject,
    block_tables: PythonObject,
) raises -> PythonObject:
    """Variable-length prefill attention over a packed batch of sequences.

    Args:
        q, k, v: Packed [total_tokens, num_heads, head_dim].
        k_cache, v_cache: Paged cache tensors.
        scale: Attention scale.
        cu_seqlens_q: Cumulative query lengths [num_seqs + 1].
        cu_seqlens_k: Cumulative key lengths [num_seqs + 1].
        block_tables: Physical block indices [num_seqs, max_blocks] or None.

    Returns:
        Packed output [total_tokens, num_q_heads, head_dim].
    """
    var num_seqs = len(cu_seqlens_q) - 1
    var outputs = Python.evaluate("[]")
    var num_q_heads = Int(py=q.shape[1])

    var use_prefix_cache = not Bool(py=block_tables.__class__.__name__.__eq__("NoneType"))

    for i in range(num_seqs):
        var q_start = Int(py=cu_seqlens_q[i])
        var q_end = Int(py=cu_seqlens_q[i + 1])
        var k_start = Int(py=cu_seqlens_k[i])
        var k_end = Int(py=cu_seqlens_k[i + 1])
        var seqlen_k = k_end - k_start

        var qi = q.narrow(0, q_start, q_end - q_start)

        var ki: PythonObject
        var vi: PythonObject
        if use_prefix_cache:
            var gathered = _gather_kv_from_cache(k_cache, v_cache, block_tables[i], seqlen_k)
            ki = gathered[0]
            vi = gathered[1]
        else:
            ki = k.narrow(0, k_start, k_end - k_start)
            vi = v.narrow(0, k_start, k_end - k_start)

        var oi = _sdpa(
            torch, F,
            qi,
            _expand_kv(ki, num_q_heads),
            _expand_kv(vi, num_q_heads),
            scale,
            True,  # is_causal
        )
        _ = outputs.append(oi)

    return torch.cat(outputs, dim=0)


fn _decode_attention(
    torch: PythonObject,
    F: PythonObject,
    q: PythonObject,
    k_cache: PythonObject,
    v_cache: PythonObject,
    scale: Float64,
    context_lens: PythonObject,
    block_tables: PythonObject,
) raises -> PythonObject:
    """Decode attention: one new token per sequence attends to full KV history.

    Args:
        q: [num_seqs, num_q_heads, head_dim]
        k_cache, v_cache: Paged cache tensors.
        scale: Attention scale.
        context_lens: [num_seqs] int32 total KV lengths per sequence.
        block_tables: [num_seqs, max_blocks] physical block indices.

    Returns:
        [num_seqs, num_q_heads, head_dim]
    """
    var num_seqs = Int(py=q.shape[0])
    var num_q_heads = Int(py=q.shape[1])
    var outputs = Python.evaluate("[]")

    for i in range(num_seqs):
        var seqlen_k = Int(py=context_lens[i])
        var gathered = _gather_kv_from_cache(k_cache, v_cache, block_tables[i], seqlen_k)
        var ki = gathered[0]
        var vi = gathered[1]

        # qi: single-token query [1, num_q_heads, head_dim]
        var qi = q.narrow(0, i, 1)
        var oi = _sdpa(
            torch, F,
            qi,
            _expand_kv(ki, num_q_heads),
            _expand_kv(vi, num_q_heads),
            scale,
            False,  # is_causal
        )
        _ = outputs.append(oi)

    return torch.cat(outputs, dim=0)


struct Attention(Copyable, Movable):
    """Multi-head attention with paged KV cache support.

    Dispatches between prefill and decode paths based on the InferenceContext.
    KV cache tensors (k_cache, v_cache) are assigned by ModelRunner after
    allocation and point into the shared global KV cache buffer.
    """

    var num_heads: Int
    var head_dim: Int
    var scale: Float64
    var num_kv_heads: Int

    var k_cache: PythonObject
    """KV cache slice for this layer: [num_blocks, block_size, num_kv_heads, head_dim]."""
    var v_cache: PythonObject

    fn __init__(
        out self,
        num_heads: Int,
        head_dim: Int,
        scale: Float64,
        num_kv_heads: Int,
    ) raises:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = PythonObject()
        self.v_cache = PythonObject()

    fn forward(
        self,
        q: PythonObject,
        k: PythonObject,
        v: PythonObject,
        ctx: InferenceContext,
    ) raises -> PythonObject:
        """Run attention forward pass.

        Args:
            q: Query [total_tokens, num_heads, head_dim].
            k: Key [total_tokens, num_kv_heads, head_dim].
            v: Value [total_tokens, num_kv_heads, head_dim].
            ctx: Current inference context with metadata tensors.

        Returns:
            Output [total_tokens, num_heads, head_dim].
        """
        var torch = Python.import_module("torch")
        var F = Python.import_module("torch.nn.functional")

        # Write new K, V into paged cache
        var has_cache = Bool(py=self.k_cache.__class__.__name__.__ne__("NoneType"))
        if has_cache and Bool(py=self.k_cache.numel().__gt__(0)):
            store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)

        if ctx.is_prefill:
            # Check if block_tables is None (Python None)
            var bt = ctx.block_tables
            return _prefill_attention(
                torch, F,
                q, k, v,
                self.k_cache, self.v_cache,
                self.scale,
                ctx.cu_seqlens_q,
                ctx.cu_seqlens_k,
                bt,
            )
        else:
            return _decode_attention(
                torch, F,
                q,
                self.k_cache, self.v_cache,
                self.scale,
                ctx.context_lens,
                ctx.block_tables,
            )
