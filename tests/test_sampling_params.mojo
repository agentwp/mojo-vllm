"""Tests for SamplingParams struct.

Mirrors tests/test_config.py (TestSamplingParams class) from nano-vllm.
Pure Mojo — no Python or model loading required.

Run:
    pixi run mojo run tests/test_sampling_params.mojo
"""

from testing import assert_equal, assert_true, assert_false

from mojavllm.sampling_params import SamplingParams


fn test_defaults() raises:
    var sp = SamplingParams()
    assert_equal(sp.temperature, Float32(1.0))
    assert_equal(sp.max_tokens, 64)
    assert_false(sp.ignore_eos)


fn test_custom_values() raises:
    var sp = SamplingParams(temperature=0.5, max_tokens=32, ignore_eos=True)
    assert_equal(sp.temperature, Float32(0.5))
    assert_equal(sp.max_tokens, 32)
    assert_true(sp.ignore_eos)


fn test_temperature_at_boundary() raises:
    # Just above the minimum allowed temperature (1e-10)
    var sp = SamplingParams(temperature=Float32(1e-9))
    assert_true(sp.temperature > Float32(0))
    assert_equal(sp.max_tokens, 64)  # other fields still default


fn test_high_temperature_accepted() raises:
    var sp = SamplingParams(temperature=Float32(10.0))
    assert_equal(sp.temperature, Float32(10.0))


fn test_max_tokens_one() raises:
    var sp = SamplingParams(max_tokens=1)
    assert_equal(sp.max_tokens, 1)


fn test_max_tokens_large() raises:
    var sp = SamplingParams(max_tokens=10000)
    assert_equal(sp.max_tokens, 10000)


fn test_ignore_eos_false_default() raises:
    var sp = SamplingParams()
    assert_false(sp.ignore_eos)


fn test_ignore_eos_true() raises:
    var sp = SamplingParams(ignore_eos=True)
    assert_true(sp.ignore_eos)


fn test_independent_instances() raises:
    var a = SamplingParams(temperature=0.1, max_tokens=10)
    var b = SamplingParams(temperature=0.9, max_tokens=99)
    assert_equal(a.temperature, Float32(0.1))
    assert_equal(b.max_tokens, 99)
    assert_equal(a.max_tokens, 10)  # a is unchanged by b


fn test_copy() raises:
    var original = SamplingParams(temperature=0.7, max_tokens=50, ignore_eos=True)
    var copy = original.copy()
    assert_equal(copy.temperature, original.temperature)
    assert_equal(copy.max_tokens, original.max_tokens)
    assert_true(copy.ignore_eos)


# ─── Runner ───────────────────────────────────────────────────────────────────

def main():
    var passed = 0
    var failed = 0

    @parameter
    fn run(name: StringLiteral, test: fn () raises -> None):
        try:
            test()
            print("  PASS", name)
            passed += 1
        except e:
            print("  FAIL", name + ":", e)
            failed += 1

    print("test_sampling_params")
    run("test_defaults", test_defaults)
    run("test_custom_values", test_custom_values)
    run("test_temperature_at_boundary", test_temperature_at_boundary)
    run("test_high_temperature_accepted", test_high_temperature_accepted)
    run("test_max_tokens_one", test_max_tokens_one)
    run("test_max_tokens_large", test_max_tokens_large)
    run("test_ignore_eos_false_default", test_ignore_eos_false_default)
    run("test_ignore_eos_true", test_ignore_eos_true)
    run("test_independent_instances", test_independent_instances)
    run("test_copy", test_copy)

    print(String(passed) + " passed, " + String(failed) + " failed\n")
    if failed > 0:
        raise Error("test_sampling_params: " + String(failed) + " test(s) failed")
