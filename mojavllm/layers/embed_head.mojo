"""Vocabulary embedding and language model head.

Mirrors nanovllm/layers/embed_head.py.
"""

from python import Python, PythonObject

from mojavllm.layers.context import InferenceContext


struct VocabEmbedding(Copyable, Movable):
    """Token embedding layer: maps token IDs to hidden state vectors.

    weight shape: [vocab_size, hidden_size]
    """

    var weight: PythonObject

    fn __init__(out self, weight: PythonObject) raises:
        self.weight = weight

    fn forward(self, x: PythonObject) raises -> PythonObject:
        """Look up embeddings for token IDs.

        Args:
            x: 1-D int64 tensor of token IDs.

        Returns:
            [len(x), hidden_size] embedding tensor.
        """
        var F = Python.import_module("torch.nn.functional")
        return F.embedding(x, self.weight)


struct LMHead(Copyable, Movable):
    """Language model head: maps hidden states to vocabulary logits.

    During prefill, only computes logits for the last token of each sequence
    (avoids computing logits for intermediate tokens).
    During decode, computes logits for all tokens (one per sequence).

    weight shape: [vocab_size, hidden_size]  (transposed by F.linear)
    """

    var weight: PythonObject

    fn __init__(out self, weight: PythonObject) raises:
        self.weight = weight

    fn forward(
        self, x: PythonObject, ctx: InferenceContext
    ) raises -> PythonObject:
        """Compute vocabulary logits.

        Args:
            x: Hidden states [total_tokens, hidden_size].
            ctx: Inference context (provides cu_seqlens_q for prefill).

        Returns:
            Logits [num_seqs, vocab_size].
        """
        var F = Python.import_module("torch.nn.functional")
        var out = x
        if ctx.is_prefill:
            # Extract only the last token of each sequence
            # cu_seqlens_q[1:] - 1 gives indices of last tokens
            var last_indices = ctx.cu_seqlens_q.narrow(0, 1, Int(py=ctx.cu_seqlens_q.shape[0]) - 1).__sub__(1)
            out = x[last_indices].contiguous()
        return F.linear(out, self.weight)
