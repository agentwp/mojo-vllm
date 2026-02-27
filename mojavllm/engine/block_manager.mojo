"""Paged KV cache block manager with hash-based prefix caching.

Mirrors nanovllm/engine/block_manager.py.

Each fixed-size block stores `block_size` tokens of KV cache. Blocks are
identified by a hash of their token content, enabling prefix deduplication
across requests.
"""

from collections import Dict
from hashlib._ahash import AHasher

from mojavllm.engine.sequence import Sequence


struct Block(Copyable, Movable):
    """A single KV cache block."""

    var block_id: Int
    """Physical index into the KV cache tensor."""

    var ref_count: Int
    """Number of sequences currently using this block."""

    var hash: UInt64
    """Hash of the token content stored in this block (for deduplication)."""

    var num_hashed_tokens: Int
    """Number of tokens whose hash is reflected in `hash` (0 = not filled)."""

    fn __init__(out self, block_id: Int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = 0
        self.num_hashed_tokens = 0


fn _hash_block(tokens: List[Int], parent_hash: UInt64, block_size: Int) -> UInt64:
    """Compute a hash for a block of tokens, chained from the parent hash.

    Uses Mojo's AHasher (from hashlib) over the token bytes.  Hashes differ
    from the Python xxhash used in the original nano-vllm, but prefix caching
    correctness is preserved within the Mojo engine.
    """
    # Use fixed comptime key; mix parent_hash as data to chain hashes
    var hasher = AHasher[SIMD[DType.uint64, 4](0, 0, 0, 0)]()
    hasher._update_with_simd(SIMD[DType.uint64, 1](parent_hash))
    for i in range(min(len(tokens), block_size)):
        hasher._update_with_simd(SIMD[DType.int64, 1](tokens[i]))
    return hasher^.finish()


struct BlockManager(Movable):
    """Manages allocation/deallocation of physical KV cache blocks.

    Implements:
    - Hash-based prefix caching: identical token prefixes share blocks.
    - Reference counting: blocks are freed only when no sequences use them.
    """

    var num_blocks: Int
    """Total number of physical blocks available."""

    var block_size: Int
    """Number of token slots per block."""

    var blocks: List[Block]
    """All physical blocks, indexed by block_id."""

    var free_blocks: List[Int]
    """Stack (LIFO) of free block IDs."""

    var hash_to_block_id: Dict[UInt64, Int]
    """Maps block content hash → physical block ID (prefix cache index)."""

    fn __init__(out self, num_blocks: Int, block_size: Int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = List[Block]()
        self.free_blocks = List[Int]()
        self.hash_to_block_id = Dict[UInt64, Int]()

        for i in range(num_blocks):
            self.blocks.append(Block(i))
            self.free_blocks.append(i)

    fn num_free_blocks(self) -> Int:
        return len(self.free_blocks)

    fn _allocate_block(mut self) -> Int:
        """Pop a block from the free pool and return its ID."""
        debug_assert(len(self.free_blocks) > 0, "No free blocks available")
        var block_id = self.free_blocks[len(self.free_blocks) - 1]
        _ = self.free_blocks.pop()
        self.blocks[block_id].ref_count = 1
        return block_id

    fn _get_or_alloc(mut self, hash: UInt64) raises -> Int:
        """Return an existing block for `hash` (incrementing ref_count),
        or allocate a new block from the free pool."""
        if hash in self.hash_to_block_id:
            var block_id = self.hash_to_block_id[hash]
            self.blocks[block_id].ref_count += 1
            return block_id
        var block_id = self._allocate_block()
        self.blocks[block_id].hash = hash
        self.hash_to_block_id[hash] = block_id
        return block_id

    fn can_allocate(self, seq: Sequence) -> Bool:
        """Check if enough free blocks exist to accommodate `seq`."""
        var needed = seq.num_blocks(self.block_size) - seq.num_cached_blocks(self.block_size)
        # Account for blocks that might be reused from prefix cache
        # (conservative check: assume no cache hits)
        return needed <= len(self.free_blocks)

    fn allocate(mut self, mut seq: Sequence) raises:
        """Allocate (or reuse from prefix cache) blocks for all tokens in `seq`.

        Fills `seq.block_table` and sets `seq.num_cached_tokens` for any
        prefix-cached blocks.
        """
        var nb = seq.num_blocks(self.block_size)
        var parent_hash: UInt64 = 0

        for i in range(nb):
            if i < len(seq.block_table):
                # Already allocated (e.g., re-scheduled after preemption)
                parent_hash = self.blocks[seq.block_table[i]].hash
                continue

            var block_tokens = seq.get_block_tokens(i, self.block_size)
            var is_full_block = (len(block_tokens) == self.block_size)

            if is_full_block:
                var h = _hash_block(block_tokens, parent_hash, self.block_size)
                var block_id = self._get_or_alloc(h)
                seq.block_table.append(block_id)
                # If this block already existed (ref_count > 1), it's cached
                if self.blocks[block_id].ref_count > 1:
                    seq.num_cached_tokens = (i + 1) * self.block_size
                self.blocks[block_id].hash = h
                self.blocks[block_id].num_hashed_tokens = self.block_size
                parent_hash = h
            else:
                # Partial (last) block: allocate fresh, no caching
                var block_id = self._allocate_block()
                seq.block_table.append(block_id)

    fn can_append(self, seq: Sequence) -> Bool:
        """Check if there is a free block for the next decode step."""
        # We need a new block only when the last block is full
        var last_num = seq.last_block_num_tokens(self.block_size)
        if last_num < self.block_size:
            return True  # There is room in the current last block
        return len(self.free_blocks) > 0

    fn may_append(mut self, mut seq: Sequence):
        """Allocate a new block for `seq` if the last block is full (decode step)."""
        var last_num = seq.last_block_num_tokens(self.block_size)
        if last_num == self.block_size:
            var block_id = self._allocate_block()
            seq.block_table.append(block_id)

    fn deallocate(mut self, mut seq: Sequence) raises:
        """Release all blocks owned by `seq`, returning them to the free pool
        when their reference count reaches zero."""
        for i in range(len(seq.block_table)):
            var block_id = seq.block_table[i]
            self.blocks[block_id].ref_count -= 1
            if self.blocks[block_id].ref_count == 0:
                # Remove from prefix cache and return to free pool
                var h = self.blocks[block_id].hash
                if h != 0 and h in self.hash_to_block_id:
                    _ = self.hash_to_block_id.pop(h)
                self.blocks[block_id].hash = 0
                self.blocks[block_id].num_hashed_tokens = 0
                self.free_blocks.append(block_id)
        seq.block_table = List[Int]()
        seq.num_cached_tokens = 0
