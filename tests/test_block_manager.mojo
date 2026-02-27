"""Tests for BlockManager (paged KV cache allocation + prefix caching).

Pure Mojo — no Python or model loading required.
Mirrors the block manager logic used by the scheduler in nano-vllm.

Run:
    pixi run mojo run tests/test_block_manager.mojo
"""

from testing import assert_equal, assert_true, assert_false

from mojavllm.engine.block_manager import BlockManager
from mojavllm.engine.sequence import Sequence


fn _tokens(n: Int, start: Int = 0) -> List[Int]:
    """Build a List[Int] of length n with values start..start+n-1."""
    var result = List[Int]()
    for i in range(n):
        result.append(start + i + 1)  # 1-indexed to avoid zero (hash sentinel)
    return result^


# ─── Initial state ────────────────────────────────────────────────────────────

fn test_initial_free_blocks() raises:
    var bm = BlockManager(10, 4)
    assert_equal(bm.num_free_blocks(), 10)


fn test_initial_free_blocks_different_sizes() raises:
    var bm = BlockManager(5, 16)
    assert_equal(bm.num_free_blocks(), 5)


# ─── Allocation ───────────────────────────────────────────────────────────────

fn test_allocate_one_full_block() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))  # exactly 1 full block
    bm.allocate(seq)
    assert_equal(bm.num_free_blocks(), 9)
    assert_equal(len(seq.block_table), 1)


fn test_allocate_partial_block() raises:
    # 3 tokens with block_size=4: 1 partial block (not hashed, not cached)
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(3))
    bm.allocate(seq)
    assert_equal(bm.num_free_blocks(), 9)
    assert_equal(len(seq.block_table), 1)


fn test_allocate_two_blocks() raises:
    # 5 tokens with block_size=4: 1 full + 1 partial = 2 blocks
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(5))
    bm.allocate(seq)
    assert_equal(bm.num_free_blocks(), 8)
    assert_equal(len(seq.block_table), 2)


fn test_allocate_sets_block_table() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))
    bm.allocate(seq)
    assert_equal(len(seq.block_table), 1)
    assert_true(seq.block_table[0] >= 0)


# ─── Deallocation ─────────────────────────────────────────────────────────────

fn test_deallocate_returns_block() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))
    bm.allocate(seq)
    assert_equal(bm.num_free_blocks(), 9)
    bm.deallocate(seq)
    assert_equal(bm.num_free_blocks(), 10)


fn test_deallocate_clears_block_table() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))
    bm.allocate(seq)
    bm.deallocate(seq)
    assert_equal(len(seq.block_table), 0)
    assert_equal(seq.num_cached_tokens, 0)


fn test_deallocate_multiple_blocks() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(8))
    bm.allocate(seq)
    assert_equal(bm.num_free_blocks(), 8)
    bm.deallocate(seq)
    assert_equal(bm.num_free_blocks(), 10)


fn test_allocate_deallocate_cycle() raises:
    var bm = BlockManager(10, 4)
    for _ in range(5):
        var seq = Sequence(_tokens(4))
        bm.allocate(seq)
        assert_equal(bm.num_free_blocks(), 9)
        bm.deallocate(seq)
        assert_equal(bm.num_free_blocks(), 10)


# ─── Prefix caching ───────────────────────────────────────────────────────────

fn test_prefix_cache_same_tokens_share_block() raises:
    var bm = BlockManager(10, 4)
    var seq_a = Sequence(_tokens(4))  # [1,2,3,4]
    bm.allocate(seq_a)
    assert_equal(bm.num_free_blocks(), 9)

    # seq_b has identical tokens → should reuse the same block
    var seq_b = Sequence(_tokens(4))  # [1,2,3,4]
    bm.allocate(seq_b)
    # No new block allocated: still 9 free
    assert_equal(bm.num_free_blocks(), 9)
    assert_equal(seq_b.num_cached_tokens, 4)


fn test_prefix_cache_different_tokens_use_different_blocks() raises:
    var bm = BlockManager(10, 4)
    var seq_a = Sequence(_tokens(4, start=0))   # [1,2,3,4]
    var seq_b = Sequence(_tokens(4, start=10))  # [11,12,13,14]
    bm.allocate(seq_a)
    bm.allocate(seq_b)
    # Two distinct full blocks consumed
    assert_equal(bm.num_free_blocks(), 8)


fn test_prefix_cache_ref_count_dealloc_first() raises:
    # Two seqs sharing a block: deallocating one does not free it
    var bm = BlockManager(10, 4)
    var seq_a = Sequence(_tokens(4))
    var seq_b = Sequence(_tokens(4))
    bm.allocate(seq_a)
    bm.allocate(seq_b)
    assert_equal(bm.num_free_blocks(), 9)

    bm.deallocate(seq_a)
    # ref_count drops to 1: block still held by seq_b
    assert_equal(bm.num_free_blocks(), 9)


fn test_prefix_cache_ref_count_dealloc_both() raises:
    # Both seqs deallocated: block returned to free pool
    var bm = BlockManager(10, 4)
    var seq_a = Sequence(_tokens(4))
    var seq_b = Sequence(_tokens(4))
    bm.allocate(seq_a)
    bm.allocate(seq_b)

    bm.deallocate(seq_a)
    bm.deallocate(seq_b)
    assert_equal(bm.num_free_blocks(), 10)


fn test_prefix_cache_partial_block_not_cached() raises:
    # A partial (last) block is never hash-cached; two seqs with same partial block
    # each allocate their own physical block.
    var bm = BlockManager(10, 4)
    var seq_a = Sequence(_tokens(3))  # partial block
    var seq_b = Sequence(_tokens(3))  # same tokens
    bm.allocate(seq_a)
    bm.allocate(seq_b)
    # Each got its own block: 2 free blocks consumed
    assert_equal(bm.num_free_blocks(), 8)
    assert_equal(seq_a.num_cached_tokens, 0)
    assert_equal(seq_b.num_cached_tokens, 0)


# ─── can_allocate ─────────────────────────────────────────────────────────────

fn test_can_allocate_with_enough_blocks() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))
    assert_true(bm.can_allocate(seq))


fn test_can_allocate_insufficient_blocks() raises:
    var bm = BlockManager(1, 4)
    var seq = Sequence(_tokens(8))  # needs 2 blocks
    assert_false(bm.can_allocate(seq))


fn test_can_allocate_exact_fit() raises:
    var bm = BlockManager(2, 4)
    var seq = Sequence(_tokens(8))  # needs exactly 2 blocks
    assert_true(bm.can_allocate(seq))


fn test_can_allocate_after_alloc_reduces_room() raises:
    var bm = BlockManager(2, 4)
    var seq_a = Sequence(_tokens(8))  # uses 2 blocks
    bm.allocate(seq_a)
    var seq_b = Sequence(_tokens(4))  # needs 1 more block
    assert_false(bm.can_allocate(seq_b))


# ─── can_append ───────────────────────────────────────────────────────────────

fn test_can_append_room_in_last_block() raises:
    # 3 tokens with block_size=4: last block has 1 slot free
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(3))
    bm.allocate(seq)
    assert_true(bm.can_append(seq))


fn test_can_append_last_block_full_free_available() raises:
    # Full block but free blocks exist → can append (new block available)
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))
    bm.allocate(seq)
    assert_true(bm.can_append(seq))


fn test_can_append_last_block_full_no_free() raises:
    # Full block AND no free blocks → cannot append
    var bm = BlockManager(1, 4)
    var seq = Sequence(_tokens(4))
    bm.allocate(seq)
    assert_equal(bm.num_free_blocks(), 0)
    assert_false(bm.can_append(seq))


# ─── may_append ───────────────────────────────────────────────────────────────

fn test_may_append_extends_table_when_full() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(4))  # full block
    bm.allocate(seq)
    var before = len(seq.block_table)
    bm.may_append(seq)
    assert_equal(len(seq.block_table), before + 1)
    assert_equal(bm.num_free_blocks(), 8)  # 1 pre-alloc + 1 new


fn test_may_append_noop_when_partial() raises:
    var bm = BlockManager(10, 4)
    var seq = Sequence(_tokens(3))  # partial block
    bm.allocate(seq)
    var before = len(seq.block_table)
    bm.may_append(seq)
    assert_equal(len(seq.block_table), before)  # no new block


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

    print("test_block_manager")
    run("test_initial_free_blocks", test_initial_free_blocks)
    run("test_initial_free_blocks_different_sizes", test_initial_free_blocks_different_sizes)
    run("test_allocate_one_full_block", test_allocate_one_full_block)
    run("test_allocate_partial_block", test_allocate_partial_block)
    run("test_allocate_two_blocks", test_allocate_two_blocks)
    run("test_allocate_sets_block_table", test_allocate_sets_block_table)
    run("test_deallocate_returns_block", test_deallocate_returns_block)
    run("test_deallocate_clears_block_table", test_deallocate_clears_block_table)
    run("test_deallocate_multiple_blocks", test_deallocate_multiple_blocks)
    run("test_allocate_deallocate_cycle", test_allocate_deallocate_cycle)
    run("test_prefix_cache_same_tokens_share_block", test_prefix_cache_same_tokens_share_block)
    run("test_prefix_cache_different_tokens_use_different_blocks", test_prefix_cache_different_tokens_use_different_blocks)
    run("test_prefix_cache_ref_count_dealloc_first", test_prefix_cache_ref_count_dealloc_first)
    run("test_prefix_cache_ref_count_dealloc_both", test_prefix_cache_ref_count_dealloc_both)
    run("test_prefix_cache_partial_block_not_cached", test_prefix_cache_partial_block_not_cached)
    run("test_can_allocate_with_enough_blocks", test_can_allocate_with_enough_blocks)
    run("test_can_allocate_insufficient_blocks", test_can_allocate_insufficient_blocks)
    run("test_can_allocate_exact_fit", test_can_allocate_exact_fit)
    run("test_can_allocate_after_alloc_reduces_room", test_can_allocate_after_alloc_reduces_room)
    run("test_can_append_room_in_last_block", test_can_append_room_in_last_block)
    run("test_can_append_last_block_full_free_available", test_can_append_last_block_full_free_available)
    run("test_can_append_last_block_full_no_free", test_can_append_last_block_full_no_free)
    run("test_may_append_extends_table_when_full", test_may_append_extends_table_when_full)
    run("test_may_append_noop_when_partial", test_may_append_noop_when_partial)

    print(String(passed) + " passed, " + String(failed) + " failed\n")
    if failed > 0:
        raise Error("test_block_manager: " + String(failed) + " test(s) failed")
