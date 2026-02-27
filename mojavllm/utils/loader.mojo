"""Model weight loader from safetensors files.

Mirrors nanovllm/utils/loader.py.

Loads weights via Python interop (safetensors library) and builds a
Qwen3ForCausalLM struct with all weights assigned to the correct layers.

The `packed_modules_mapping` from the original nano-vllm is implemented
here: HuggingFace checkpoint weights named `q_proj`, `k_proj`, `v_proj` are
packed into a single `qkv_proj` tensor; `gate_proj`+`up_proj` → `gate_up_proj`.
"""

from python import Python, PythonObject
from collections import Dict

from mojavllm.config import Config
from mojavllm.layers.rotary_embedding import RotaryEmbedding
from mojavllm.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM


fn _py_list(items: List[PythonObject]) raises -> PythonObject:
    """Build a Python list from a Mojo List[PythonObject]."""
    var lst = Python.evaluate("[]")
    for i in range(len(items)):
        _ = lst.append(items[i])
    return lst


fn load_weights(model_path: String, device: String) raises -> PythonObject:
    """Load all safetensors weights from `model_path` into a Python dict.

    Returns:
        dict[str, torch.Tensor] with all weights on CPU (will be moved to
        device during model construction).
    """
    var os = Python.import_module("os")
    var glob_mod = Python.import_module("glob")
    var safetensors = Python.import_module("safetensors.torch")

    var weights = Python.evaluate("{}")
    var pattern = os.path.join(model_path, "*.safetensors")
    var files = glob_mod.glob(pattern)

    var torch = Python.import_module("torch")
    for file in files:
        var loaded = safetensors.load_file(String(file), device="cpu")
        # Merge into weights dict
        for key in loaded:
            weights[key] = loaded[key]

    return weights


fn _get_weight(
    weights: PythonObject,
    name: String,
    device: String,
) raises -> PythonObject:
    """Retrieve a weight by name and move it to `device`."""
    return weights[name].to(device)


fn _get_weight_or_none(
    weights: PythonObject,
    name: String,
    device: String,
) raises -> PythonObject:
    """Retrieve a weight if present, else return Python None."""
    try:
        return weights[name].to(device)
    except:
        return PythonObject()  # None


fn _build_qkv_weight(
    weights: PythonObject,
    prefix: String,
    device: String,
) raises -> PythonObject:
    """Concatenate q_proj + k_proj + v_proj into a single qkv_proj weight.

    Args:
        prefix: Layer prefix, e.g. "model.layers.0.self_attn".

    Returns:
        Concatenated tensor [q_size + k_size + v_size, hidden_size].
    """
    var torch = Python.import_module("torch")
    var q = _get_weight(weights, prefix + ".q_proj.weight", device)
    var k = _get_weight(weights, prefix + ".k_proj.weight", device)
    var v = _get_weight(weights, prefix + ".v_proj.weight", device)
    var tensors = Python.evaluate("[]")
    _ = tensors.append(q)
    _ = tensors.append(k)
    _ = tensors.append(v)
    return torch.cat(tensors, dim=0)


fn _build_gate_up_weight(
    weights: PythonObject,
    prefix: String,
    device: String,
) raises -> PythonObject:
    """Concatenate gate_proj + up_proj into a single gate_up_proj weight."""
    var torch = Python.import_module("torch")
    var gate = _get_weight(weights, prefix + ".gate_proj.weight", device)
    var up = _get_weight(weights, prefix + ".up_proj.weight", device)
    var tensors = Python.evaluate("[]")
    _ = tensors.append(gate)
    _ = tensors.append(up)
    return torch.cat(tensors, dim=0)


fn load_model(config: Config) raises -> Qwen3ForCausalLM:
    """Load a Qwen3ForCausalLM from `config.model` (safetensors format).

    Args:
        config: Initialized Config struct with model path and architecture params.

    Returns:
        Fully constructed Qwen3ForCausalLM with all weights loaded on `config.device`.
    """
    var device = config.device
    var weights = load_weights(config.model, device)
    var torch = Python.import_module("torch")

    # Check if model uses Q/K per-head normalization
    # Qwen3 uses qk_norms when attention_bias is False (default)
    var builtins = Python.import_module("builtins")
    var has_qk_norm = True
    if Bool(py=builtins.hasattr(config.hf_config, "attention_bias")):
        has_qk_norm = not Bool(py=config.hf_config.attention_bias)

    # Build decoder layers
    var layers = List[Qwen3DecoderLayer]()
    for layer_idx in range(config.num_hidden_layers):
        var pfx = "model.layers." + String(layer_idx)
        var attn_pfx = pfx + ".self_attn"
        var mlp_pfx = pfx + ".mlp"

        var qkv_weight = _build_qkv_weight(weights, attn_pfx, device)
        var o_weight = _get_weight(weights, attn_pfx + ".o_proj.weight", device)

        # Q/K norm weights (Qwen3 naming: q_norm, k_norm)
        var q_norm_w: PythonObject
        var k_norm_w: PythonObject
        if has_qk_norm:
            q_norm_w = _get_weight(weights, attn_pfx + ".q_norm.weight", device)
            k_norm_w = _get_weight(weights, attn_pfx + ".k_norm.weight", device)
        else:
            # Create dummy 1-element weight tensors (won't be used)
            q_norm_w = torch.ones(1, device=device)
            k_norm_w = torch.ones(1, device=device)

        var gate_up_weight = _build_gate_up_weight(weights, mlp_pfx, device)
        var down_weight = _get_weight(weights, mlp_pfx + ".down_proj.weight", device)

        var input_ln_w = _get_weight(weights, pfx + ".input_layernorm.weight", device)
        var post_attn_ln_w = _get_weight(
            weights, pfx + ".post_attention_layernorm.weight", device
        )

        layers.append(
            Qwen3DecoderLayer(
                config,
                qkv_weight,
                o_weight,
                q_norm_w,
                k_norm_w,
                gate_up_weight,
                down_weight,
                input_ln_w,
                post_attn_ln_w,
                has_qk_norm,
            )
        )

    var embed_weight = _get_weight(weights, "model.embed_tokens.weight", device)
    var norm_weight = _get_weight(weights, "model.norm.weight", device)

    # Qwen3 typically ties lm_head weights to embed_tokens
    # Use try/except to check dict membership without Python lambda workarounds
    var lm_head_weight: PythonObject
    try:
        lm_head_weight = _get_weight(weights, "lm_head.weight", device)
    except:
        lm_head_weight = embed_weight  # tied weights

    return Qwen3ForCausalLM(config, embed_weight, layers, norm_weight, lm_head_weight)
