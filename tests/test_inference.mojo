"""End-to-end inference tests.

Mirrors tests/test_inference.py from nano-vllm.
Loads Qwen3-0.6B once and reuses it across all tests.
Uses max_model_len=128 to keep warmup fast.
Skips gracefully if the model is not found.

Run:
    pixi run mojo run -I . tests/test_inference.mojo
"""

from python import Python
from testing import assert_equal, assert_true

from mojavllm.config import Config
from mojavllm.engine.llm_engine import GenerationOutput, LLMEngine
from mojavllm.sampling_params import SamplingParams


fn _model_path() raises -> String:
    var os = Python.import_module("os")
    return String(os.path.expanduser("~/huggingface/Qwen3-0.6B/"))


fn _model_exists() raises -> Bool:
    var os = Python.import_module("os")
    return Bool(py=os.path.isdir(os.path.expanduser("~/huggingface/Qwen3-0.6B/")))


fn sp(
    max_tokens: Int = 12,
    temperature: Float32 = 0.6,
    ignore_eos: Bool = False,
) -> SamplingParams:
    """Shorthand SamplingParams with sensible test defaults."""
    return SamplingParams(temperature=temperature, max_tokens=max_tokens, ignore_eos=ignore_eos)


fn assert_valid_outputs(outputs: List[GenerationOutput], expected_count: Int) raises:
    """Assert that outputs is a valid list of expected_count generation results."""
    assert_equal(len(outputs), expected_count)
    for i in range(len(outputs)):
        assert_true(len(outputs[i].token_ids) > 0)


# ─── Prompt-length tests ──────────────────────────────────────────────────────

fn test_single_word_prompt(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Hello")
    var outputs = llm.generate(prompts, sp())
    assert_valid_outputs(outputs, 1)


fn test_medium_prompt(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("What is the capital city of France?")
    var outputs = llm.generate(prompts, sp(max_tokens=8))
    assert_valid_outputs(outputs, 1)


fn test_single_character_prompt(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("A")
    var outputs = llm.generate(prompts, sp())
    assert_valid_outputs(outputs, 1)


fn test_numeric_prompt(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("42")
    var outputs = llm.generate(prompts, sp())
    assert_valid_outputs(outputs, 1)


# ─── Single-request tests ─────────────────────────────────────────────────────

fn test_basic_generation(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Tell me a joke.")
    var outputs = llm.generate(prompts, sp(max_tokens=16))
    assert_valid_outputs(outputs, 1)


fn test_output_token_ids_within_max_tokens(mut llm: LLMEngine) raises:
    var max_tok = 8
    var prompts = List[String]()
    prompts.append("Hello")
    var outputs = llm.generate(prompts, sp(max_tokens=max_tok))
    assert_valid_outputs(outputs, 1)
    assert_true(len(outputs[0].token_ids) <= max_tok)


fn test_output_count_equals_input_count(mut llm: LLMEngine) raises:
    for n in range(1, 4):
        var prompts = List[String]()
        for _ in range(n):
            prompts.append("test")
        var outputs = llm.generate(prompts, sp(max_tokens=4))
        assert_equal(len(outputs), n)


# ─── Batch tests ──────────────────────────────────────────────────────────────

fn test_batch_of_two(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Hello")
    prompts.append("Goodbye")
    var outputs = llm.generate(prompts, sp())
    assert_valid_outputs(outputs, 2)


fn test_batch_of_four(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("What color is the sky?")
    prompts.append("Name a country in Europe.")
    prompts.append("What is 1 + 1?")
    prompts.append("Say hello.")
    var outputs = llm.generate(prompts, sp(max_tokens=8))
    assert_valid_outputs(outputs, 4)


fn test_batch_all_token_ids_non_empty(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("A")
    prompts.append("B")
    prompts.append("C")
    var outputs = llm.generate(prompts, sp(max_tokens=4))
    for i in range(len(outputs)):
        assert_true(len(outputs[i].token_ids) > 0)


fn test_repeated_prompt_prefix_cache(mut llm: LLMEngine) raises:
    # Same prompt twice: second should hit prefix cache
    var prompts = List[String]()
    prompts.append("What is the capital of France?")
    prompts.append("What is the capital of France?")
    var outputs = llm.generate(prompts, sp(max_tokens=8))
    assert_valid_outputs(outputs, 2)


fn test_varied_length_prompts(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Hi")
    prompts.append("Explain what the sun is in one sentence.")
    var outputs = llm.generate(prompts, sp(max_tokens=12))
    assert_valid_outputs(outputs, 2)


# ─── Boundary / edge-case tests ───────────────────────────────────────────────

fn test_max_tokens_one(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Hello")
    var outputs = llm.generate(prompts, SamplingParams(max_tokens=1))
    assert_valid_outputs(outputs, 1)
    assert_equal(len(outputs[0].token_ids), 1)


fn test_ignore_eos_generates_exactly_max_tokens(mut llm: LLMEngine) raises:
    var max_tok = 10
    var prompts = List[String]()
    prompts.append("Hi")
    var outputs = llm.generate(
        prompts,
        SamplingParams(max_tokens=max_tok, temperature=0.6, ignore_eos=True),
    )
    assert_valid_outputs(outputs, 1)
    assert_equal(len(outputs[0].token_ids), max_tok)


fn test_low_temperature_valid_output(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Hello")
    var outputs = llm.generate(
        prompts, SamplingParams(max_tokens=8, temperature=Float32(1e-9))
    )
    assert_valid_outputs(outputs, 1)


fn test_high_temperature_valid_output(mut llm: LLMEngine) raises:
    var prompts = List[String]()
    prompts.append("Hello")
    var outputs = llm.generate(
        prompts, SamplingParams(max_tokens=8, temperature=Float32(5.0))
    )
    assert_valid_outputs(outputs, 1)


fn test_token_ids_list_input(mut llm: LLMEngine) raises:
    # Pre-tokenized input: verify add_request_tokens doesn't crash
    var token_ids = List[Int]()
    token_ids.append(100)
    token_ids.append(200)
    token_ids.append(300)
    llm.add_request_tokens(token_ids, sp())
    while not llm.is_finished():
        _ = llm.step()
    # No crash = pass


# ─── Runner ───────────────────────────────────────────────────────────────────

def main():
    var passed = 0
    var failed = 0

    # Check model availability
    var has_model = False
    try:
        has_model = _model_exists()
    except:
        pass

    if not has_model:
        print("test_inference: SKIP (model not found at ~/huggingface/Qwen3-0.6B/)")
        print("0 passed, 0 failed, tests skipped\n")
        return

    print("Loading model (this may take a moment)...")
    var config = Config(
        model=_model_path(),
        max_num_batched_tokens=512,
        max_num_seqs=8,
        max_model_len=128,
        memory_utilization=0.75,
    )
    var llm = LLMEngine(config)
    print("Model loaded.\n")
    print("test_inference")

    try:
        test_single_word_prompt(llm)
        print("  PASS test_single_word_prompt")
        passed += 1
    except e:
        print("  FAIL test_single_word_prompt:", e)
        failed += 1

    try:
        test_medium_prompt(llm)
        print("  PASS test_medium_prompt")
        passed += 1
    except e:
        print("  FAIL test_medium_prompt:", e)
        failed += 1

    try:
        test_single_character_prompt(llm)
        print("  PASS test_single_character_prompt")
        passed += 1
    except e:
        print("  FAIL test_single_character_prompt:", e)
        failed += 1

    try:
        test_numeric_prompt(llm)
        print("  PASS test_numeric_prompt")
        passed += 1
    except e:
        print("  FAIL test_numeric_prompt:", e)
        failed += 1

    try:
        test_basic_generation(llm)
        print("  PASS test_basic_generation")
        passed += 1
    except e:
        print("  FAIL test_basic_generation:", e)
        failed += 1

    try:
        test_output_token_ids_within_max_tokens(llm)
        print("  PASS test_output_token_ids_within_max_tokens")
        passed += 1
    except e:
        print("  FAIL test_output_token_ids_within_max_tokens:", e)
        failed += 1

    try:
        test_output_count_equals_input_count(llm)
        print("  PASS test_output_count_equals_input_count")
        passed += 1
    except e:
        print("  FAIL test_output_count_equals_input_count:", e)
        failed += 1

    try:
        test_batch_of_two(llm)
        print("  PASS test_batch_of_two")
        passed += 1
    except e:
        print("  FAIL test_batch_of_two:", e)
        failed += 1

    try:
        test_batch_of_four(llm)
        print("  PASS test_batch_of_four")
        passed += 1
    except e:
        print("  FAIL test_batch_of_four:", e)
        failed += 1

    try:
        test_batch_all_token_ids_non_empty(llm)
        print("  PASS test_batch_all_token_ids_non_empty")
        passed += 1
    except e:
        print("  FAIL test_batch_all_token_ids_non_empty:", e)
        failed += 1

    try:
        test_repeated_prompt_prefix_cache(llm)
        print("  PASS test_repeated_prompt_prefix_cache")
        passed += 1
    except e:
        print("  FAIL test_repeated_prompt_prefix_cache:", e)
        failed += 1

    try:
        test_varied_length_prompts(llm)
        print("  PASS test_varied_length_prompts")
        passed += 1
    except e:
        print("  FAIL test_varied_length_prompts:", e)
        failed += 1

    try:
        test_max_tokens_one(llm)
        print("  PASS test_max_tokens_one")
        passed += 1
    except e:
        print("  FAIL test_max_tokens_one:", e)
        failed += 1

    try:
        test_ignore_eos_generates_exactly_max_tokens(llm)
        print("  PASS test_ignore_eos_generates_exactly_max_tokens")
        passed += 1
    except e:
        print("  FAIL test_ignore_eos_generates_exactly_max_tokens:", e)
        failed += 1

    try:
        test_low_temperature_valid_output(llm)
        print("  PASS test_low_temperature_valid_output")
        passed += 1
    except e:
        print("  FAIL test_low_temperature_valid_output:", e)
        failed += 1

    try:
        test_high_temperature_valid_output(llm)
        print("  PASS test_high_temperature_valid_output")
        passed += 1
    except e:
        print("  FAIL test_high_temperature_valid_output:", e)
        failed += 1

    try:
        test_token_ids_list_input(llm)
        print("  PASS test_token_ids_list_input")
        passed += 1
    except e:
        print("  FAIL test_token_ids_list_input:", e)
        failed += 1

    print(String(passed) + " passed, " + String(failed) + " failed\n")
    if failed > 0:
        raise Error("test_inference: " + String(failed) + " test(s) failed")
