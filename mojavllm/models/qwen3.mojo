"""Qwen3 transformer model architecture.

Mirrors nanovllm/models/qwen3.py.

Weight tensors are stored as PythonObject (torch.Tensor) and all compute
is delegated to torch via Python interop. The Mojo structs provide the
module hierarchy and forward() dispatch.
"""

from python import Python, PythonObject

from mojavllm.config import Config
from mojavllm.layers.activation import silu_and_mul
from mojavllm.layers.attention import Attention
from mojavllm.layers.context import InferenceContext
from mojavllm.layers.embed_head import LMHead, VocabEmbedding
from mojavllm.layers.layernorm import RMSNorm
from mojavllm.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from mojavllm.layers.rotary_embedding import RotaryEmbedding


fn _py_list2(a: PythonObject, b: PythonObject) raises -> PythonObject:
    var lst = Python.evaluate("[]")
    _ = lst.append(a)
    _ = lst.append(b)
    return lst


struct Qwen3Attention(Copyable, Movable):
    """Multi-head attention block for Qwen3.

    Features:
    - GQA (grouped-query attention): fewer KV heads than Q heads
    - RoPE position encoding
    - Optional per-head Q/K normalization (qk_norms)
    """

    var qkv_proj: QKVParallelLinear
    var o_proj: RowParallelLinear
    var rotary_emb: RotaryEmbedding
    var attn: Attention

    # Optional per-head normalizations (used in Qwen3 when no bias)
    var q_norm: RMSNorm
    var k_norm: RMSNorm
    var has_qk_norm: Bool

    var num_heads: Int
    var num_kv_heads: Int
    var head_dim: Int

    fn __init__(
        out self,
        config: Config,
        qkv_weight: PythonObject,
        o_weight: PythonObject,
        q_norm_weight: PythonObject,
        k_norm_weight: PythonObject,
        has_qk_norm: Bool,
    ) raises:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        self.qkv_proj = QKVParallelLinear(
            qkv_weight,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )
        self.o_proj = RowParallelLinear(o_weight)
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            self.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            config.device,
        )
        var scale = 1.0 / (Float64(self.head_dim) ** 0.5)
        self.attn = Attention(
            self.num_heads, self.head_dim, scale, self.num_kv_heads
        )
        self.has_qk_norm = has_qk_norm
        self.q_norm = RMSNorm(q_norm_weight)
        self.k_norm = RMSNorm(k_norm_weight)

    fn forward(
        self,
        hidden_states: PythonObject,
        positions: PythonObject,
        ctx: InferenceContext,
    ) raises -> PythonObject:
        var torch = Python.import_module("torch")
        var total_tokens = hidden_states.shape[0]

        # QKV projection and split
        var qkv = self.qkv_proj.forward(hidden_states)
        var split = self.qkv_proj.split_qkv(qkv)
        var q = split[0]
        var k = split[1]
        var v = split[2]

        # Optional Q/K normalization
        if self.has_qk_norm:
            # Reshape to [total_tokens * num_heads, head_dim] for norm
            var q_flat = q.reshape(-1, self.head_dim)
            var k_flat = k.reshape(-1, self.head_dim)
            q = self.q_norm.forward(q_flat).view(total_tokens, self.num_heads, self.head_dim)
            k = self.k_norm.forward(k_flat).view(total_tokens, self.num_kv_heads, self.head_dim)

        # Apply RoPE
        var rope_out = self.rotary_emb.forward(positions, q, k)
        q = rope_out[0]
        k = rope_out[1]

        # Attention
        var attn_out = self.attn.forward(q, k, v, ctx)

        # Reshape output: [total_tokens, num_heads, head_dim] → [total_tokens, hidden_size]
        var out = attn_out.reshape(total_tokens, self.num_heads * self.head_dim)

        # Output projection
        return self.o_proj.forward(out)


struct Qwen3MLP(Copyable, Movable):
    """Gated feedforward network for Qwen3.

    Uses SiLU activation: out = silu(gate_proj(x)) * up_proj(x)
    Weights are packed: gate_up_proj = [gate_proj | up_proj] along dim 0.
    """

    var gate_up_proj: MergedColumnParallelLinear
    var down_proj: RowParallelLinear

    fn __init__(
        out self,
        gate_up_weight: PythonObject,
        down_weight: PythonObject,
        intermediate_size: Int,
    ) raises:
        var sizes = List[Int]()
        sizes.append(intermediate_size)
        sizes.append(intermediate_size)
        self.gate_up_proj = MergedColumnParallelLinear(gate_up_weight, sizes)
        self.down_proj = RowParallelLinear(down_weight)

    fn forward(self, x: PythonObject) raises -> PythonObject:
        var gate_up = self.gate_up_proj.forward(x)
        var activated = silu_and_mul(gate_up)
        return self.down_proj.forward(activated)


struct Qwen3DecoderLayer(Copyable, Movable):
    """A single Qwen3 transformer decoder layer.

    Structure:
      residual, hidden = input_layernorm(hidden) + residual  [fused]
      hidden = self_attn(hidden)
      residual, hidden = post_attention_layernorm(hidden) + residual  [fused]
      hidden = mlp(hidden)
      output = hidden + residual
    """

    var self_attn: Qwen3Attention
    var mlp: Qwen3MLP
    var input_layernorm: RMSNorm
    var post_attention_layernorm: RMSNorm

    fn __init__(
        out self,
        config: Config,
        qkv_weight: PythonObject,
        o_weight: PythonObject,
        q_norm_weight: PythonObject,
        k_norm_weight: PythonObject,
        gate_up_weight: PythonObject,
        down_weight: PythonObject,
        input_ln_weight: PythonObject,
        post_attn_ln_weight: PythonObject,
        has_qk_norm: Bool,
    ) raises:
        self.self_attn = Qwen3Attention(
            config,
            qkv_weight,
            o_weight,
            q_norm_weight,
            k_norm_weight,
            has_qk_norm,
        )
        self.mlp = Qwen3MLP(gate_up_weight, down_weight, config.intermediate_size)
        self.input_layernorm = RMSNorm(input_ln_weight)
        self.post_attention_layernorm = RMSNorm(post_attn_ln_weight)

    fn forward(
        self,
        hidden_states: PythonObject,
        positions: PythonObject,
        residual: PythonObject,
        ctx: InferenceContext,
    ) raises -> Tuple[PythonObject, PythonObject]:
        """Run one decoder layer.

        Returns:
            (hidden_states, residual) for the next layer.
        """
        # Input LayerNorm (fused with residual add)
        var norm_out = self.input_layernorm.forward_with_residual(hidden_states, residual)
        var normed = norm_out[0]
        var new_residual = norm_out[1]

        # Self-attention
        var attn_out = self.self_attn.forward(normed, positions, ctx)

        # Post-attention LayerNorm (fused with residual add)
        var post_norm_out = self.post_attention_layernorm.forward_with_residual(attn_out, new_residual)
        var normed2 = post_norm_out[0]
        new_residual = post_norm_out[1]

        # MLP
        var mlp_out = self.mlp.forward(normed2)

        return Tuple(mlp_out, new_residual)


struct Qwen3Model(Copyable, Movable):
    """Stack of Qwen3 decoder layers with embedding."""

    var embed_tokens: VocabEmbedding
    var layers: List[Qwen3DecoderLayer]
    var norm: RMSNorm

    fn __init__(
        out self,
        config: Config,
        embed_weight: PythonObject,
        layers: List[Qwen3DecoderLayer],
        norm_weight: PythonObject,
    ) raises:
        self.embed_tokens = VocabEmbedding(embed_weight)
        self.layers = layers.copy()
        self.norm = RMSNorm(norm_weight)

    fn forward(
        self,
        input_ids: PythonObject,
        positions: PythonObject,
        ctx: InferenceContext,
    ) raises -> PythonObject:
        var torch = Python.import_module("torch")

        var hidden_states = self.embed_tokens.forward(input_ids)
        var residual = torch.zeros_like(hidden_states)

        for i in range(len(self.layers)):
            var layer_out = self.layers[i].forward(hidden_states, positions, residual, ctx)
            hidden_states = layer_out[0]
            residual = layer_out[1]

        # Final norm (fused with last residual)
        var final_out = self.norm.forward_with_residual(hidden_states, residual)
        return final_out[0]


struct Qwen3ForCausalLM(Copyable, Movable):
    """Complete Qwen3 model for causal language modeling."""

    var model: Qwen3Model
    var lm_head: LMHead

    fn __init__(
        out self,
        config: Config,
        embed_weight: PythonObject,
        layers: List[Qwen3DecoderLayer],
        norm_weight: PythonObject,
        lm_head_weight: PythonObject,
    ) raises:
        self.model = Qwen3Model(config, embed_weight, layers, norm_weight)
        self.lm_head = LMHead(lm_head_weight)

    fn forward(
        self,
        input_ids: PythonObject,
        positions: PythonObject,
        ctx: InferenceContext,
    ) raises -> PythonObject:
        """Run the full model and return hidden states."""
        return self.model.forward(input_ids, positions, ctx)

    fn compute_logits(
        self,
        hidden_states: PythonObject,
        ctx: InferenceContext,
    ) raises -> PythonObject:
        """Project hidden states to vocabulary logits."""
        return self.lm_head.forward(hidden_states, ctx)
