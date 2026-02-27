"""Tests for Config — requires Python interop and the Qwen3-0.6B model.

Mirrors tests/test_config.py (TestConfig class) from nano-vllm.
Skips gracefully if the model is not found.

Run:
    pixi run mojo run tests/test_config.mojo
"""

from python import Python
from testing import assert_equal, assert_true

from mojavllm.config import Config


fn _model_path() raises -> String:
    var os = Python.import_module("os")
    return String(os.path.expanduser("~/huggingface/Qwen3-0.6B/"))


fn _model_exists() raises -> Bool:
    var os = Python.import_module("os")
    var path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    return Bool(py=os.path.isdir(path))


# ─── Config field validation ──────────────────────────────────────────────────

fn test_valid_config() raises:
    var cfg = Config(_model_path(), max_model_len=128)
    assert_equal(cfg.max_model_len, 128)
    assert_equal(cfg.kvcache_block_size, 256)
    assert_true(cfg.memory_utilization == 0.75)
    assert_equal(cfg.num_kvcache_blocks, -1)


fn test_max_model_len_capped_by_model() raises:
    # Very large max_model_len should be silently capped to model's maximum
    var large = 999999
    var cfg = Config(_model_path(), max_model_len=large, max_num_batched_tokens=large)
    assert_true(cfg.max_model_len <= cfg.max_position_embeddings)
    assert_true(cfg.max_model_len > 0)


fn test_num_kvcache_blocks_initially_unset() raises:
    var cfg = Config(_model_path())
    # -1 means "not yet set" — ModelRunner fills this in at runtime
    assert_equal(cfg.num_kvcache_blocks, -1)


fn test_kvcache_block_size_default() raises:
    var cfg = Config(_model_path())
    assert_equal(cfg.kvcache_block_size, 256)


fn test_kvcache_block_size_custom() raises:
    var cfg = Config(_model_path(), kvcache_block_size=64)
    assert_equal(cfg.kvcache_block_size, 64)


fn test_memory_utilization_custom() raises:
    var cfg = Config(_model_path(), memory_utilization=0.5)
    assert_true(cfg.memory_utilization == 0.5)


# ─── Device selection ─────────────────────────────────────────────────────────

fn test_device_auto_resolves_to_concrete() raises:
    var cfg = Config(_model_path(), device="auto")
    # "auto" should never remain as the device string
    assert_true(
        cfg.device == "cpu" or cfg.device == "mps" or cfg.device == "cuda"
    )


fn test_device_cpu_explicit() raises:
    var cfg = Config(_model_path(), device="cpu")
    assert_equal(cfg.device, "cpu")


# ─── Architecture parameters populated from HuggingFace config ───────────────

fn test_architecture_fields_positive() raises:
    var cfg = Config(_model_path())
    assert_true(cfg.num_hidden_layers > 0)
    assert_true(cfg.num_attention_heads > 0)
    assert_true(cfg.num_key_value_heads > 0)
    assert_true(cfg.hidden_size > 0)
    assert_true(cfg.intermediate_size > 0)
    assert_true(cfg.vocab_size > 0)
    assert_true(cfg.max_position_embeddings > 0)
    assert_true(cfg.head_dim > 0)
    assert_true(cfg.rope_theta > 0.0)


fn test_head_dim_consistent() raises:
    var cfg = Config(_model_path())
    # head_dim should equal hidden_size // num_attention_heads, or an explicit field
    # Qwen3 sets head_dim explicitly (may differ from hidden_size//num_heads), so just
    # verify it's a reasonable positive integer
    assert_true(cfg.head_dim > 0)
    assert_true(cfg.head_dim <= cfg.hidden_size)


fn test_invalid_model_path_raises() raises:
    var caught = False
    try:
        var cfg = Config("/nonexistent/model/path")
        _ = cfg.num_hidden_layers  # force use to prevent optimization
    except:
        caught = True
    assert_true(caught)


# ─── Runner ───────────────────────────────────────────────────────────────────

def main():
    var passed = 0
    var failed = 0
    var skipped = 0

    # Check model availability once
    var has_model = False
    try:
        has_model = _model_exists()
    except:
        pass

    if not has_model:
        print("test_config: SKIP (model not found at ~/huggingface/Qwen3-0.6B/)")
        print("0 passed, 0 failed, tests skipped\n")
        return

    @parameter
    fn run(name: StringLiteral, test: fn () raises -> None):
        try:
            test()
            print("  PASS", name)
            passed += 1
        except e:
            print("  FAIL", name + ":", e)
            failed += 1

    print("test_config")
    run("test_valid_config", test_valid_config)
    run("test_max_model_len_capped_by_model", test_max_model_len_capped_by_model)
    run("test_num_kvcache_blocks_initially_unset", test_num_kvcache_blocks_initially_unset)
    run("test_kvcache_block_size_default", test_kvcache_block_size_default)
    run("test_kvcache_block_size_custom", test_kvcache_block_size_custom)
    run("test_memory_utilization_custom", test_memory_utilization_custom)
    run("test_device_auto_resolves_to_concrete", test_device_auto_resolves_to_concrete)
    run("test_device_cpu_explicit", test_device_cpu_explicit)
    run("test_architecture_fields_positive", test_architecture_fields_positive)
    run("test_head_dim_consistent", test_head_dim_consistent)
    run("test_invalid_model_path_raises", test_invalid_model_path_raises)

    print(String(passed) + " passed, " + String(failed) + " failed\n")
    if failed > 0:
        raise Error("test_config: " + String(failed) + " test(s) failed")
