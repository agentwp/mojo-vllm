"""Inference context passed to all layer forward methods.

Mirrors nanovllm/utils/context.py, but as an explicit struct parameter
instead of a module-level global. This is the idiomatic Mojo approach and
avoids global singleton initialization complexity.

The context is created once per model step in ModelRunner and passed
explicitly to the model's forward() method, which propagates it to each
layer.
"""

from python import PythonObject


struct InferenceContext(ImplicitlyCopyable, Movable):
    """Holds per-step metadata needed by attention and LM head layers.

    Fields mirror the Python `Context` dataclass:
      - is_prefill: True during prefill, False during decode.
      - cu_seqlens_q: Cumulative sequence lengths for queries (prefill).
      - cu_seqlens_k: Cumulative sequence lengths for keys (prefill).
      - max_seqlen_q: Maximum query sequence length (prefill).
      - max_seqlen_k: Maximum key sequence length (prefill).
      - slot_mapping: Flat KV cache slot indices for writing new K/V.
      - context_lens: Per-sequence total context lengths (decode).
      - block_tables: Physical block indices per sequence (decode/prefix).
    """

    var is_prefill: Bool

    # Prefill-specific (PythonObject = torch.Tensor | None)
    var cu_seqlens_q: PythonObject
    var cu_seqlens_k: PythonObject
    var max_seqlen_q: Int
    var max_seqlen_k: Int

    # Both phases
    var slot_mapping: PythonObject

    # Decode-specific
    var context_lens: PythonObject
    var block_tables: PythonObject

    fn __init__(out self):
        """Default (empty) context — all tensor fields are Python None."""
        self.is_prefill = False
        self.cu_seqlens_q = PythonObject()
        self.cu_seqlens_k = PythonObject()
        self.max_seqlen_q = 0
        self.max_seqlen_k = 0
        self.slot_mapping = PythonObject()
        self.context_lens = PythonObject()
        self.block_tables = PythonObject()

    fn __init__(
        out self,
        is_prefill: Bool,
        cu_seqlens_q: PythonObject,
        cu_seqlens_k: PythonObject,
        max_seqlen_q: Int,
        max_seqlen_k: Int,
        slot_mapping: PythonObject,
        context_lens: PythonObject,
        block_tables: PythonObject,
    ):
        self.is_prefill = is_prefill
        self.cu_seqlens_q = cu_seqlens_q
        self.cu_seqlens_k = cu_seqlens_k
        self.max_seqlen_q = max_seqlen_q
        self.max_seqlen_k = max_seqlen_k
        self.slot_mapping = slot_mapping
        self.context_lens = context_lens
        self.block_tables = block_tables
