"""Continuous batching scheduler.

Mirrors nanovllm/engine/scheduler.py.

Maintains a waiting queue and a running set of sequences, managing
transitions between them and orchestrating preemption when KV cache
blocks are exhausted.

Uses an ID-based design to avoid Mojo ownership issues:
  - `seqs`: Dict[Int, Sequence] is the master store keyed by seq_id.
  - `waiting` / `running`: List[Int] hold seq_ids only.
"""

from collections import Dict

from mojavllm.config import Config
from mojavllm.engine.block_manager import BlockManager
from mojavllm.engine.sequence import Sequence, WAITING, RUNNING, FINISHED


struct Scheduler(Movable):
    """Schedules sequences for prefill and decode phases.

    The scheduler drives the outer inference loop:
      1. `schedule()` returns a batch of sequences and a flag indicating
         whether this is a prefill batch (True) or a decode batch (False).
      2. After the model runner produces token IDs, `postprocess()` appends
         the new tokens and marks finished sequences.
    """

    var max_num_seqs: Int
    var max_num_batched_tokens: Int
    var eos: Int
    var block_size: Int

    var block_manager: BlockManager

    # Master sequence store: seq_id → Sequence
    var seqs: Dict[Int, Sequence]

    # Ordered waiting queue (front = highest priority)
    var waiting: List[Int]

    # Currently running sequence IDs
    var running: List[Int]

    # Monotonically increasing sequence ID counter
    var next_seq_id: Int

    fn __init__(out self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )
        self.seqs = Dict[Int, Sequence]()
        self.waiting = List[Int]()
        self.running = List[Int]()
        self.next_seq_id = 0

    fn is_finished(self) -> Bool:
        return len(self.waiting) == 0 and len(self.running) == 0

    fn add(mut self, mut seq: Sequence) raises:
        """Assign a unique seq_id and add the sequence to the waiting queue."""
        seq.seq_id = self.next_seq_id
        self.next_seq_id += 1
        var seq_id = seq.seq_id
        self.seqs[seq_id] = seq.copy()
        self.waiting.append(seq_id)

    fn _preempt(mut self, seq_id: Int) raises:
        """Move a running sequence back to the front of the waiting queue."""
        var seq = self.seqs[seq_id].copy()
        seq.status = WAITING
        self.block_manager.deallocate(seq)
        self.seqs[seq_id] = seq^
        # Insert at front of waiting queue
        self.waiting.insert(0, seq_id)
        # Remove from running
        for i in range(len(self.running)):
            if self.running[i] == seq_id:
                _ = self.running.pop(i)
                break

    fn schedule(mut self) raises -> Tuple[List[Int], Bool]:
        """Select sequences for the next model step.

        Returns:
            A tuple of (scheduled_seq_ids, is_prefill).
            - is_prefill=True: all returned sequences are in prefill phase.
            - is_prefill=False: all returned sequences are in decode phase.
        """
        # --- Prefill phase ---
        var scheduled: List[Int] = List[Int]()
        var num_seqs = 0
        var num_batched_tokens = 0

        var i = 0
        while i < len(self.waiting) and num_seqs < self.max_num_seqs:
            var seq_id = self.waiting[i]
            var seq = self.seqs[seq_id].copy()
            var seq_len = len(seq)
            var new_tokens = seq_len - seq.num_cached_tokens

            if (
                num_batched_tokens + new_tokens > self.max_num_batched_tokens
                or not self.block_manager.can_allocate(seq)
            ):
                break

            num_seqs += 1
            num_batched_tokens += new_tokens
            self.block_manager.allocate(seq)
            seq.status = RUNNING
            self.seqs[seq_id] = seq^
            scheduled.append(seq_id)
            self.running.append(seq_id)
            i += 1

        # Remove scheduled from waiting (they were at front of list)
        for _ in range(len(scheduled)):
            _ = self.waiting.pop(0)

        if len(scheduled) > 0:
            return Tuple(scheduled^, True)

        # --- Decode phase ---
        scheduled = List[Int]()
        num_seqs = 0
        var j = 0
        while j < len(self.running) and num_seqs < self.max_num_seqs:
            var seq_id = self.running[j]
            var seq = self.seqs[seq_id].copy()

            # Ensure there is room to append the next KV block if needed
            while not self.block_manager.can_append(seq):
                if len(self.running) > 1:
                    # Preempt the last running sequence
                    var last_id = self.running[len(self.running) - 1]
                    self._preempt(last_id)
                    # Refresh seq reference after preemption might have shifted running
                    seq = self.seqs[seq_id].copy()
                else:
                    # Must preempt current sequence itself
                    self._preempt(seq_id)
                    seq_id = -1
                    break

            if seq_id == -1:
                # Current sequence was preempted; restart decode scan
                j = 0
                scheduled = List[Int]()
                num_seqs = 0
                continue

            self.block_manager.may_append(seq)
            self.seqs[seq_id] = seq^
            scheduled.append(seq_id)
            num_seqs += 1
            j += 1

        debug_assert(len(scheduled) > 0, "Scheduler produced empty decode batch")
        return Tuple(scheduled^, False)

    fn postprocess(
        mut self, seq_ids: List[Int], token_ids: List[Int]
    ) raises -> List[Bool]:
        """Append generated tokens; mark finished sequences.

        Returns a list of booleans indicating which sequences are now finished.
        """
        var finished = List[Bool]()
        for k in range(len(seq_ids)):
            var seq_id = seq_ids[k]
            var token_id = token_ids[k]
            var seq = self.seqs[seq_id].copy()

            seq.append_token(token_id)

            var is_done = (
                (not seq.ignore_eos and token_id == self.eos)
                or seq.num_completion_tokens() == seq.max_tokens
            )

            if is_done:
                seq.status = FINISHED
                self.block_manager.deallocate(seq)
                # Remove from running list
                for i in range(len(self.running)):
                    if self.running[i] == seq_id:
                        _ = self.running.pop(i)
                        break
                finished.append(True)
            else:
                finished.append(False)

            self.seqs[seq_id] = seq^

        return finished^
