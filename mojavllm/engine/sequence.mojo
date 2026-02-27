"""Sequence state management for the inference engine."""

from mojavllm.sampling_params import SamplingParams


# SequenceStatus constants (replaces Python Enum)
comptime WAITING: Int = 0
comptime RUNNING: Int = 1
comptime FINISHED: Int = 2


struct Sequence(Copyable, Movable, Sized):
    """Tracks the state of a single generation request.

    Mirrors nanovllm/engine/sequence.py. Stores input+output token IDs,
    the block table for the paged KV cache, and sampling configuration.

    Note: `seq_id` is assigned by the Scheduler when `add()` is called
    (via the scheduler's `next_seq_id` counter), not auto-incremented here.
    This avoids the need for a mutable module-level global.
    """

    var seq_id: Int
    """Unique identifier for this sequence (set by Scheduler.add())."""

    var status: Int
    """SequenceStatus constant: WAITING, RUNNING, or FINISHED."""

    var token_ids: List[Int]
    """All token IDs (prompt + completion tokens appended as generated)."""

    var num_prompt_tokens: Int
    """Number of tokens in the original prompt."""

    var num_tokens: Int
    """Total token count (prompt + completion so far)."""

    var num_cached_tokens: Int
    """Tokens already present in the KV cache (prefix cache hits)."""

    var block_table: List[Int]
    """Physical KV cache block IDs assigned to this sequence."""

    # Sampling parameters
    var temperature: Float32
    var max_tokens: Int
    var ignore_eos: Bool

    fn __init__(
        out self,
        token_ids: List[Int],
        sampling_params: SamplingParams = SamplingParams(),
    ):
        """Create a new Sequence from a list of prompt token IDs.

        Args:
            token_ids: Prompt token IDs.
            sampling_params: Generation parameters.
        """
        self.seq_id = -1  # Will be set by Scheduler.add()
        self.status = WAITING
        self.token_ids = token_ids.copy()
        self.num_prompt_tokens = len(token_ids)
        self.num_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.block_table = List[Int]()
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    fn __len__(self) -> Int:
        return self.num_tokens

    fn last_token(self) -> Int:
        """Return the most recently appended token ID."""
        return self.token_ids[self.num_tokens - 1]

    fn num_completion_tokens(self) -> Int:
        return self.num_tokens - self.num_prompt_tokens

    fn prompt_token_ids(self) -> List[Int]:
        var result = List[Int]()
        for i in range(self.num_prompt_tokens):
            result.append(self.token_ids[i])
        return result^

    fn completion_token_ids(self) -> List[Int]:
        var result = List[Int]()
        for i in range(self.num_prompt_tokens, self.num_tokens):
            result.append(self.token_ids[i])
        return result^

    fn num_cached_blocks(self, block_size: Int) -> Int:
        return self.num_cached_tokens // block_size

    fn num_blocks(self, block_size: Int) -> Int:
        return (self.num_tokens + block_size - 1) // block_size

    fn last_block_num_tokens(self, block_size: Int) -> Int:
        var nb = self.num_blocks(block_size)
        return self.num_tokens - (nb - 1) * block_size

    fn get_block_tokens(self, block_idx: Int, block_size: Int) -> List[Int]:
        """Return the token IDs stored in block `block_idx`."""
        var start = block_idx * block_size
        var end = min(start + block_size, self.num_tokens)
        var result = List[Int]()
        for i in range(start, end):
            result.append(self.token_ids[i])
        return result^

    fn append_token(mut self, token_id: Int):
        """Append a newly generated token."""
        self.token_ids.append(token_id)
        self.num_tokens += 1

    fn is_finished(self) -> Bool:
        return self.status == FINISHED
