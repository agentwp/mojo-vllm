"""Tests for the Sequence struct.

Pure Mojo — no Python or model loading required.
Covers all computed properties and mutation methods.

Run:
    pixi run mojo run tests/test_sequence.mojo
"""

from testing import assert_equal, assert_true, assert_false

from mojavllm.engine.sequence import Sequence, WAITING, RUNNING, FINISHED
from mojavllm.sampling_params import SamplingParams


fn _tokens(n: Int) -> List[Int]:
    """Build a List[Int] of length n with values 0..n-1."""
    var result = List[Int]()
    for i in range(n):
        result.append(i)
    return result^


# ─── Status constants ─────────────────────────────────────────────────────────

fn test_status_constants() raises:
    assert_equal(WAITING, 0)
    assert_equal(RUNNING, 1)
    assert_equal(FINISHED, 2)


# ─── Construction ─────────────────────────────────────────────────────────────

fn test_initial_state() raises:
    var seq = Sequence(_tokens(4))
    assert_equal(seq.seq_id, -1)
    assert_equal(seq.status, WAITING)
    assert_equal(len(seq), 4)
    assert_equal(seq.num_prompt_tokens, 4)
    assert_equal(seq.num_tokens, 4)
    assert_equal(seq.num_cached_tokens, 0)
    assert_equal(len(seq.block_table), 0)
    assert_false(seq.is_finished())


fn test_default_sampling_params() raises:
    var seq = Sequence(_tokens(3))
    assert_equal(seq.temperature, Float32(1.0))
    assert_equal(seq.max_tokens, 64)
    assert_false(seq.ignore_eos)


fn test_custom_sampling_params() raises:
    var sp = SamplingParams(temperature=0.5, max_tokens=32, ignore_eos=True)
    var seq = Sequence(_tokens(2), sp)
    assert_equal(seq.temperature, Float32(0.5))
    assert_equal(seq.max_tokens, 32)
    assert_true(seq.ignore_eos)


fn test_empty_prompt() raises:
    var tokens = List[Int]()
    var seq = Sequence(tokens)
    assert_equal(len(seq), 0)
    assert_equal(seq.num_prompt_tokens, 0)


# ─── __len__ ──────────────────────────────────────────────────────────────────

fn test_len() raises:
    for n in range(1, 6):
        var seq = Sequence(_tokens(n))
        assert_equal(len(seq), n)


# ─── append_token ─────────────────────────────────────────────────────────────

fn test_append_token_increments_length() raises:
    var seq = Sequence(_tokens(3))
    seq.append_token(99)
    assert_equal(len(seq), 4)
    assert_equal(seq.num_tokens, 4)
    assert_equal(seq.num_prompt_tokens, 3)  # prompt length unchanged


fn test_append_token_last_token() raises:
    var seq = Sequence(_tokens(3))
    seq.append_token(42)
    assert_equal(seq.last_token(), 42)


fn test_append_token_multiple() raises:
    var seq = Sequence(_tokens(2))
    seq.append_token(10)
    seq.append_token(20)
    seq.append_token(30)
    assert_equal(len(seq), 5)
    assert_equal(seq.last_token(), 30)
    assert_equal(seq.num_completion_tokens(), 3)


# ─── num_completion_tokens ────────────────────────────────────────────────────

fn test_num_completion_tokens_zero() raises:
    var seq = Sequence(_tokens(4))
    assert_equal(seq.num_completion_tokens(), 0)


fn test_num_completion_tokens_after_append() raises:
    var seq = Sequence(_tokens(3))
    seq.append_token(100)
    seq.append_token(200)
    assert_equal(seq.num_completion_tokens(), 2)


# ─── num_blocks ───────────────────────────────────────────────────────────────

fn test_num_blocks_exact() raises:
    # 4 tokens / block_size=4 → exactly 1 block
    var seq = Sequence(_tokens(4))
    assert_equal(seq.num_blocks(4), 1)


fn test_num_blocks_partial() raises:
    # 5 tokens / block_size=4 → 2 blocks (second is partial)
    var seq = Sequence(_tokens(5))
    assert_equal(seq.num_blocks(4), 2)


fn test_num_blocks_one_token() raises:
    var seq = Sequence(_tokens(1))
    assert_equal(seq.num_blocks(4), 1)


fn test_num_blocks_multiple_full() raises:
    # 8 tokens / block_size=4 → 2 full blocks
    var seq = Sequence(_tokens(8))
    assert_equal(seq.num_blocks(4), 2)


# ─── last_block_num_tokens ────────────────────────────────────────────────────

fn test_last_block_num_tokens_full() raises:
    var seq = Sequence(_tokens(8))
    assert_equal(seq.last_block_num_tokens(4), 4)


fn test_last_block_num_tokens_partial_one() raises:
    var seq = Sequence(_tokens(5))
    assert_equal(seq.last_block_num_tokens(4), 1)


fn test_last_block_num_tokens_partial_three() raises:
    var seq = Sequence(_tokens(7))
    assert_equal(seq.last_block_num_tokens(4), 3)


fn test_last_block_num_tokens_single_block() raises:
    var seq = Sequence(_tokens(3))
    assert_equal(seq.last_block_num_tokens(4), 3)


# ─── get_block_tokens ─────────────────────────────────────────────────────────

fn test_get_block_tokens_first_block() raises:
    var tokens = List[Int]()
    for i in range(8):
        tokens.append(i * 10)
    var seq = Sequence(tokens)
    var block0 = seq.get_block_tokens(0, 4)
    assert_equal(len(block0), 4)
    assert_equal(block0[0], 0)
    assert_equal(block0[1], 10)
    assert_equal(block0[3], 30)


fn test_get_block_tokens_second_block() raises:
    var tokens = List[Int]()
    for i in range(8):
        tokens.append(i * 10)
    var seq = Sequence(tokens)
    var block1 = seq.get_block_tokens(1, 4)
    assert_equal(len(block1), 4)
    assert_equal(block1[0], 40)
    assert_equal(block1[3], 70)


fn test_get_block_tokens_partial_last() raises:
    var seq = Sequence(_tokens(5))
    var last = seq.get_block_tokens(1, 4)
    assert_equal(len(last), 1)
    assert_equal(last[0], 4)


# ─── prompt / completion token ID extraction ──────────────────────────────────

fn test_prompt_token_ids() raises:
    var seq = Sequence(_tokens(3))
    seq.append_token(100)
    seq.append_token(200)
    var prompt = seq.prompt_token_ids()
    assert_equal(len(prompt), 3)
    assert_equal(prompt[0], 0)
    assert_equal(prompt[2], 2)


fn test_completion_token_ids() raises:
    var seq = Sequence(_tokens(3))
    seq.append_token(100)
    seq.append_token(200)
    var comp = seq.completion_token_ids()
    assert_equal(len(comp), 2)
    assert_equal(comp[0], 100)
    assert_equal(comp[1], 200)


fn test_prompt_ids_unchanged_after_appends() raises:
    var seq = Sequence(_tokens(4))
    for i in range(5):
        seq.append_token(i + 100)
    var prompt = seq.prompt_token_ids()
    assert_equal(len(prompt), 4)


# ─── num_cached_blocks ────────────────────────────────────────────────────────

fn test_num_cached_blocks_zero() raises:
    var seq = Sequence(_tokens(8))
    assert_equal(seq.num_cached_blocks(4), 0)


fn test_num_cached_blocks_after_setting() raises:
    var seq = Sequence(_tokens(8))
    seq.num_cached_tokens = 4
    assert_equal(seq.num_cached_blocks(4), 1)


# ─── is_finished / status ─────────────────────────────────────────────────────

fn test_is_finished_waiting() raises:
    var seq = Sequence(_tokens(2))
    assert_false(seq.is_finished())


fn test_is_finished_running() raises:
    var seq = Sequence(_tokens(2))
    seq.status = RUNNING
    assert_false(seq.is_finished())


fn test_is_finished_finished() raises:
    var seq = Sequence(_tokens(2))
    seq.status = FINISHED
    assert_true(seq.is_finished())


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

    print("test_sequence")
    run("test_status_constants", test_status_constants)
    run("test_initial_state", test_initial_state)
    run("test_default_sampling_params", test_default_sampling_params)
    run("test_custom_sampling_params", test_custom_sampling_params)
    run("test_empty_prompt", test_empty_prompt)
    run("test_len", test_len)
    run("test_append_token_increments_length", test_append_token_increments_length)
    run("test_append_token_last_token", test_append_token_last_token)
    run("test_append_token_multiple", test_append_token_multiple)
    run("test_num_completion_tokens_zero", test_num_completion_tokens_zero)
    run("test_num_completion_tokens_after_append", test_num_completion_tokens_after_append)
    run("test_num_blocks_exact", test_num_blocks_exact)
    run("test_num_blocks_partial", test_num_blocks_partial)
    run("test_num_blocks_one_token", test_num_blocks_one_token)
    run("test_num_blocks_multiple_full", test_num_blocks_multiple_full)
    run("test_last_block_num_tokens_full", test_last_block_num_tokens_full)
    run("test_last_block_num_tokens_partial_one", test_last_block_num_tokens_partial_one)
    run("test_last_block_num_tokens_partial_three", test_last_block_num_tokens_partial_three)
    run("test_last_block_num_tokens_single_block", test_last_block_num_tokens_single_block)
    run("test_get_block_tokens_first_block", test_get_block_tokens_first_block)
    run("test_get_block_tokens_second_block", test_get_block_tokens_second_block)
    run("test_get_block_tokens_partial_last", test_get_block_tokens_partial_last)
    run("test_prompt_token_ids", test_prompt_token_ids)
    run("test_completion_token_ids", test_completion_token_ids)
    run("test_prompt_ids_unchanged_after_appends", test_prompt_ids_unchanged_after_appends)
    run("test_num_cached_blocks_zero", test_num_cached_blocks_zero)
    run("test_num_cached_blocks_after_setting", test_num_cached_blocks_after_setting)
    run("test_is_finished_waiting", test_is_finished_waiting)
    run("test_is_finished_running", test_is_finished_running)
    run("test_is_finished_finished", test_is_finished_finished)

    print(String(passed) + " passed, " + String(failed) + " failed\n")
    if failed > 0:
        raise Error("test_sequence: " + String(failed) + " test(s) failed")
