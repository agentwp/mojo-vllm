"""Model runner: KV cache allocation, batch preparation, and model execution.

Mirrors nanovllm/engine/model_runner.py.

Responsibilities:
  1. Load and warm up the model.
  2. Allocate the paged KV cache based on available memory.
  3. Build input tensors from Sequence objects for prefill and decode.
  4. Execute the model forward pass and return sampled token IDs.
"""

from python import Python, PythonObject
from collections import Dict

from mojavllm.config import Config
from mojavllm.engine.sequence import Sequence
from mojavllm.layers.attention import Attention
from mojavllm.layers.context import InferenceContext
from mojavllm.layers.sampler import Sampler
from mojavllm.models.qwen3 import Qwen3ForCausalLM
from mojavllm.utils.loader import load_model
from mojavllm.utils.tensor_utils import list_to_torch, list2d_to_torch, torch_to_list


struct ModelRunner(Movable):
    """Drives model inference for a single step (prefill or decode).

    The KV cache is a single torch.Tensor of shape:
      [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]

    Each Attention layer in the model receives a per-layer slice (view) of
    this tensor assigned during `allocate_kv_cache()`.
    """

    var config: Config
    var model: Qwen3ForCausalLM
    var sampler: Sampler
    var kv_cache: PythonObject
    """Shared KV cache tensor on `config.device`."""

    var _torch: PythonObject

    fn __init__(out self, mut config: Config) raises:
        """Initialize model runner, load weights, warm up, allocate KV cache.

        Args:
            config: Mutable Config — num_kvcache_blocks will be set by this init.
        """
        self._torch = Python.import_module("torch")
        self.config = config
        self.sampler = Sampler()

        # Load model weights
        self.model = load_model(config)

        # Placeholder KV cache (overwritten by allocate_kv_cache)
        self.kv_cache = PythonObject()

        # Warm up the model with a dummy batch (JIT/trace compilation)
        self._warmup()

        # Now allocate the real KV cache
        self._allocate_kv_cache(config)

        # Propagate num_kvcache_blocks back to config
        config.num_kvcache_blocks = self.config.num_kvcache_blocks

    fn _warmup(mut self) raises:
        """Run a dummy prefill to trigger any JIT compilation / caching."""
        var cfg = self.config
        var max_tokens = cfg.max_num_batched_tokens
        var max_len = cfg.max_model_len
        var num_seqs = max(1, min(max_tokens // max_len, cfg.max_num_seqs))

        # Build dummy input: num_seqs * max_len tokens, all zero
        var total = num_seqs * max_len
        var torch = self._torch
        var input_ids = torch.zeros(
            total, dtype=torch.int64, device=cfg.device
        )
        var positions = torch.arange(
            max_len, dtype=torch.int64, device=cfg.device
        ).repeat(num_seqs)

        # Cumulative seq lens for prefill context
        var cu_q_list = Python.evaluate("[]")
        _ = cu_q_list.append(0)
        for i in range(num_seqs):
            _ = cu_q_list.append((i + 1) * max_len)
        var cu_seqlens_q = torch.tensor(cu_q_list, dtype=torch.int32, device=cfg.device)
        var cu_seqlens_k = cu_seqlens_q

        # Dummy slot_mapping (-1 = skip, no cache write during warmup)
        var slot_mapping = torch.full(
            Python.evaluate("[" + String(total) + "]"),
            -1, dtype=torch.int32, device=cfg.device
        )

        var ctx = InferenceContext(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_len,
            max_len,
            slot_mapping,
            PythonObject(),
            PythonObject(),
        )

        _ = self.model.forward(input_ids, positions, ctx)

    fn _allocate_kv_cache(mut self, mut config: Config) raises:
        """Estimate available memory and allocate the global KV cache tensor."""
        var psutil = Python.import_module("psutil")
        var torch = self._torch

        var num_kv_heads = config.num_key_value_heads
        var head_dim = config.head_dim
        var num_layers = config.num_hidden_layers
        var block_size = config.kvcache_block_size

        # Bytes per block: 2 (K+V) * layers * block_size * kv_heads * head_dim * dtype_bytes
        # Use bfloat16 (2 bytes) as default dtype
        var dtype_bytes = 2
        var block_bytes = (
            2 * num_layers * block_size * num_kv_heads * head_dim * dtype_bytes
        )

        var vmem = psutil.virtual_memory()
        var available = Int(py=vmem.available) * Int(config.memory_utilization * 1000) // 1000
        var num_blocks = available // block_bytes

        debug_assert(
            num_blocks > 0,
            "Insufficient RAM for KV cache. Reduce memory_utilization or max_model_len.",
        )

        config.num_kvcache_blocks = num_blocks
        self.config.num_kvcache_blocks = num_blocks

        # Determine dtype from hf_config
        var dtype = torch.bfloat16
        if Bool(py=Python.evaluate("hasattr")(config.hf_config, "torch_dtype")):
            dtype = config.hf_config.torch_dtype

        # Allocate the full KV cache tensor
        self.kv_cache = torch.empty(
            Python.evaluate(
                "[2, " + String(num_layers) + ", " + String(num_blocks) + ", "
                + String(block_size) + ", " + String(num_kv_heads) + ", "
                + String(head_dim) + "]"
            ),
            dtype=dtype,
            device=config.device,
        )

        # Wire per-layer KV slices into the model's Attention modules
        self._assign_kv_slices(config)

    fn _assign_kv_slices(mut self, config: Config) raises:
        """Assign per-layer KV cache slices to each Attention layer.

        kv_cache shape: [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        Layer i gets:
          k_cache = kv_cache[0, i]  shape [num_blocks, block_size, num_kv_heads, head_dim]
          v_cache = kv_cache[1, i]  same
        """
        for i in range(config.num_hidden_layers):
            self.model.model.layers[i].self_attn.attn.k_cache = self.kv_cache[0, i]
            self.model.model.layers[i].self_attn.attn.v_cache = self.kv_cache[1, i]

    fn _prepare_block_tables(
        self, seqs: List[Sequence], seq_ids: List[Int]
    ) raises -> PythonObject:
        """Build a padded 2-D block table tensor [num_seqs, max_blocks]."""
        var max_len = 0
        for i in range(len(seq_ids)):
            var seq_id = seq_ids[i]
            # Find seq in seqs by id
            for j in range(len(seqs)):
                if seqs[j].seq_id == seq_id:
                    if len(seqs[j].block_table) > max_len:
                        max_len = len(seqs[j].block_table)
                    break

        var rows = List[List[Int]]()
        for i in range(len(seq_ids)):
            var seq_id = seq_ids[i]
            var row = List[Int]()
            for j in range(len(seqs)):
                if seqs[j].seq_id == seq_id:
                    for k in range(len(seqs[j].block_table)):
                        row.append(seqs[j].block_table[k])
                    # Pad with -1
                    while len(row) < max_len:
                        row.append(-1)
                    break
            rows.append(row^)

        return list2d_to_torch(rows, "torch.int32", self.config.device)

    fn prepare_prefill(
        self,
        seqs: List[Sequence],
        seq_ids: List[Int],
    ) raises -> Tuple[PythonObject, PythonObject, InferenceContext]:
        """Build prefill inputs and context for the given sequences.

        Returns:
            (input_ids, positions, context)
        """
        var device = self.config.device
        var block_size = self.config.kvcache_block_size

        var input_ids_list = List[Int]()
        var positions_list = List[Int]()
        var cu_seqlens_q = List[Int]()
        var cu_seqlens_k = List[Int]()
        var slot_mapping_list = List[Int]()
        var has_prefix_cache = False
        cu_seqlens_q.append(0)
        cu_seqlens_k.append(0)
        var max_seqlen_q = 0
        var max_seqlen_k = 0

        # Find each seq by its ID
        for i in range(len(seq_ids)):
            var seq_id = seq_ids[i]
            for j in range(len(seqs)):
                if seqs[j].seq_id != seq_id:
                    continue
                var seq = seqs[j].copy()
                var seqlen = len(seq)
                var cached = seq.num_cached_tokens
                var new_len = seqlen - cached

                # Input tokens: uncached portion
                for t in range(cached, seqlen):
                    input_ids_list.append(seq.token_ids[t])
                    positions_list.append(t)

                cu_seqlens_q.append(cu_seqlens_q[len(cu_seqlens_q) - 1] + new_len)
                cu_seqlens_k.append(cu_seqlens_k[len(cu_seqlens_k) - 1] + seqlen)
                if new_len > max_seqlen_q:
                    max_seqlen_q = new_len
                if seqlen > max_seqlen_k:
                    max_seqlen_k = seqlen

                # Slot mapping for uncached blocks
                for blk_i in range(seq.num_cached_blocks(block_size), seq.num_blocks(block_size)):
                    var start = seq.block_table[blk_i] * block_size
                    var end: Int
                    if blk_i != seq.num_blocks(block_size) - 1:
                        end = start + block_size
                    else:
                        end = start + seq.last_block_num_tokens(block_size)
                    for s in range(start, end):
                        slot_mapping_list.append(s)

                if cached > 0:
                    has_prefix_cache = True
                break

        var input_ids = list_to_torch(input_ids_list, "torch.int64", device)
        var positions = list_to_torch(positions_list, "torch.int64", device)
        var cu_q = list_to_torch(cu_seqlens_q, "torch.int32", device)
        var cu_k = list_to_torch(cu_seqlens_k, "torch.int32", device)
        var slot_map = list_to_torch(slot_mapping_list, "torch.int32", device)

        var block_tables = PythonObject()  # None
        if has_prefix_cache:
            block_tables = self._prepare_block_tables(seqs, seq_ids)

        var ctx = InferenceContext(
            True,
            cu_q, cu_k,
            max_seqlen_q, max_seqlen_k,
            slot_map,
            PythonObject(),  # context_lens unused in prefill
            block_tables,
        )
        return Tuple(input_ids, positions, ctx)

    fn prepare_decode(
        self,
        seqs: List[Sequence],
        seq_ids: List[Int],
    ) raises -> Tuple[PythonObject, PythonObject, InferenceContext]:
        """Build decode inputs and context for the given sequences.

        Returns:
            (input_ids, positions, context)
        """
        var device = self.config.device
        var block_size = self.config.kvcache_block_size

        var input_ids_list = List[Int]()
        var positions_list = List[Int]()
        var slot_mapping_list = List[Int]()
        var context_lens_list = List[Int]()

        for i in range(len(seq_ids)):
            var seq_id = seq_ids[i]
            for j in range(len(seqs)):
                if seqs[j].seq_id != seq_id:
                    continue
                var seq = seqs[j].copy()
                input_ids_list.append(seq.last_token())
                positions_list.append(len(seq) - 1)
                context_lens_list.append(len(seq))
                # Slot = last position in last block
                var last_slot = (
                    seq.block_table[len(seq.block_table) - 1] * block_size
                    + seq.last_block_num_tokens(block_size) - 1
                )
                slot_mapping_list.append(last_slot)
                break

        var input_ids = list_to_torch(input_ids_list, "torch.int64", device)
        var positions = list_to_torch(positions_list, "torch.int64", device)
        var slot_map = list_to_torch(slot_mapping_list, "torch.int32", device)
        var context_lens = list_to_torch(context_lens_list, "torch.int32", device)
        var block_tables = self._prepare_block_tables(seqs, seq_ids)

        var ctx = InferenceContext(
            False,
            PythonObject(), PythonObject(),  # cu_seqlens unused in decode
            0, 0,
            slot_map,
            context_lens,
            block_tables,
        )
        return Tuple(input_ids, positions, ctx)

    fn run(
        self,
        seqs: List[Sequence],
        seq_ids: List[Int],
        is_prefill: Bool,
    ) raises -> List[Int]:
        """Execute one model step and return sampled token IDs.

        Args:
            seqs: All active sequences (for block table lookup).
            seq_ids: IDs of sequences in this batch.
            is_prefill: True for prefill, False for decode.

        Returns:
            List of sampled token IDs, one per sequence in `seq_ids`.
        """
        var torch = self._torch

        var input_ids: PythonObject
        var positions: PythonObject
        var ctx: InferenceContext

        if is_prefill:
            var prep = self.prepare_prefill(seqs, seq_ids)
            input_ids = prep[0]
            positions = prep[1]
            ctx = prep[2]
        else:
            var prep = self.prepare_decode(seqs, seq_ids)
            input_ids = prep[0]
            positions = prep[1]
            ctx = prep[2]

        # Build temperatures tensor
        var temps = List[Float32]()
        for i in range(len(seq_ids)):
            var sid = seq_ids[i]
            for j in range(len(seqs)):
                if seqs[j].seq_id == sid:
                    temps.append(seqs[j].temperature)
                    break

        var temp_list = Python.evaluate("[]")
        for i in range(len(temps)):
            _ = temp_list.append(Float64(temps[i]))
        var temperatures = torch.tensor(
            temp_list, dtype=torch.float32, device=self.config.device
        )

        # Run model without gradient tracking
        # Use torch.inference_mode() via explicit enter/exit since Mojo's `with`
        # statement does not directly support Python context managers.
        var no_grad = torch.inference_mode()
        _ = no_grad.__enter__()
        var hidden_states = self.model.forward(input_ids, positions, ctx)
        var logits = self.model.compute_logits(hidden_states, ctx)
        var token_ids_tensor = self.sampler.forward(logits, temperatures)
        _ = no_grad.__exit__(PythonObject(), PythonObject(), PythonObject())

        return torch_to_list(token_ids_tensor)
