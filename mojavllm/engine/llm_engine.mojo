"""LLM inference engine: orchestrates tokenization, scheduling, and execution.

Mirrors nanovllm/engine/llm_engine.py.

The engine drives the full generate() loop:
  1. Tokenize string prompts (via Python transformers).
  2. Create Sequence objects and add them to the scheduler.
  3. Repeatedly call step() until all sequences are finished.
  4. Decode output token IDs back to text.
"""

from python import Python, PythonObject
from collections import Dict

from mojavllm.config import Config
from mojavllm.engine.model_runner import ModelRunner
from mojavllm.engine.scheduler import Scheduler
from mojavllm.engine.sequence import Sequence, FINISHED
from mojavllm.sampling_params import SamplingParams


struct GenerationOutput(Copyable, Movable):
    """Output for a single prompt."""

    var prompt: String
    var token_ids: List[Int]
    var text: String

    fn __init__(out self, prompt: String, token_ids: List[Int], text: String):
        self.prompt = prompt
        self.token_ids = token_ids.copy()
        self.text = text


struct LLMEngine(Movable):
    """Orchestrates tokenization, scheduling, model execution, and decoding.

    Usage:
        var engine = LLMEngine(config)
        var outputs = engine.generate(prompts, sampling_params)
    """

    var config: Config
    var model_runner: ModelRunner
    var scheduler: Scheduler
    var tokenizer: PythonObject
    """HuggingFace AutoTokenizer (Python object)."""

    fn __init__(out self, mut config: Config) raises:
        """Initialize the engine.

        Loads the model, allocates KV cache, initializes the scheduler and tokenizer.

        Args:
            config: Mutable Config — num_kvcache_blocks set during model_runner init.
        """
        self.config = config

        # Load model and allocate KV cache (updates config.num_kvcache_blocks)
        self.model_runner = ModelRunner(config)

        # Initialize scheduler after KV cache is allocated
        self.scheduler = Scheduler(config)

        # Load tokenizer
        var transformers = Python.import_module("transformers")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(config.model)

        # Set EOS token ID
        self.config.eos = Int(py=self.tokenizer.eos_token_id)
        self.scheduler.eos = self.config.eos

    fn add_request(
        mut self,
        prompt: String,
        sampling_params: SamplingParams,
    ) raises:
        """Tokenize `prompt` and add the resulting Sequence to the scheduler."""
        var token_ids_py = self.tokenizer.encode(prompt)
        var n = len(token_ids_py)
        var token_ids = List[Int]()
        for i in range(n):
            token_ids.append(Int(py=token_ids_py[i]))
        var seq = Sequence(token_ids, sampling_params)
        self.scheduler.add(seq)

    fn add_request_tokens(
        mut self,
        token_ids: List[Int],
        sampling_params: SamplingParams,
    ) raises:
        """Add a pre-tokenized sequence to the scheduler."""
        var seq = Sequence(token_ids, sampling_params)
        self.scheduler.add(seq)

    fn is_finished(self) -> Bool:
        return self.scheduler.is_finished()

    fn step(mut self) raises -> List[Int]:
        """Run one inference step (prefill or decode batch).

        Returns:
            List of seq_ids whose generation finished in this step.
        """
        var sched_out = self.scheduler.schedule()
        var seq_ids = sched_out[0].copy()
        var is_prefill = sched_out[1]

        # Collect current snapshots of all sequences for the model runner
        var all_seqs = List[Sequence]()
        var all_seq_keys = List[Int]()
        for key in self.scheduler.seqs.keys():
            all_seq_keys.append(key)
        for ki in range(len(all_seq_keys)):
            all_seqs.append(self.scheduler.seqs[all_seq_keys[ki]].copy())

        var token_ids = self.model_runner.run(all_seqs, seq_ids, is_prefill)

        var finished_ids = List[Int]()
        if not is_prefill:
            var finished_flags = self.scheduler.postprocess(seq_ids, token_ids)
            for i in range(len(seq_ids)):
                if finished_flags[i]:
                    finished_ids.append(seq_ids[i])

        return finished_ids^

    fn generate(
        mut self,
        prompts: List[String],
        sampling_params: SamplingParams,
    ) raises -> List[GenerationOutput]:
        """Generate completions for a list of prompts.

        Args:
            prompts: List of prompt strings to complete.
            sampling_params: Sampling configuration applied to all prompts.

        Returns:
            List of GenerationOutput, one per prompt, in the same order.
        """
        return self._generate_impl(prompts, sampling_params)

    fn _generate_impl(
        mut self,
        prompts: List[String],
        sampling_params: SamplingParams,
    ) raises -> List[GenerationOutput]:
        """Internal implementation of generate()."""
        var tqdm_mod = Python.import_module("tqdm")

        # Track which seq_id maps to which prompt index
        var seq_id_to_prompt_idx = Dict[Int, Int]()
        var num_prompts = len(prompts)

        # Tokenize and enqueue all prompts
        for i in range(num_prompts):
            var token_ids_py = self.tokenizer.encode(prompts[i])
            var n = len(token_ids_py)
            var token_ids = List[Int]()
            for j in range(n):
                token_ids.append(Int(py=token_ids_py[j]))
            var seq = Sequence(token_ids, sampling_params)
            self.scheduler.add(seq)
            seq_id_to_prompt_idx[seq.seq_id] = i

        # Collect outputs indexed by prompt position
        var outputs = List[GenerationOutput]()
        for _ in range(num_prompts):
            outputs.append(GenerationOutput("", List[Int](), ""))

        # Progress bar via tqdm
        var pbar = tqdm_mod.tqdm(total=num_prompts, desc="Generating")

        while not self.scheduler.is_finished():
            var sched_out = self.scheduler.schedule()
            var seq_ids = sched_out[0].copy()
            var is_prefill = sched_out[1]

            # Collect sequence snapshots
            var all_seqs = List[Sequence]()
            var all_seq_keys = List[Int]()
            for key in self.scheduler.seqs.keys():
                all_seq_keys.append(key)
            for ki in range(len(all_seq_keys)):
                all_seqs.append(self.scheduler.seqs[all_seq_keys[ki]].copy())

            var token_ids = self.model_runner.run(all_seqs, seq_ids, is_prefill)

            if not is_prefill:
                var finished_flags = self.scheduler.postprocess(seq_ids, token_ids)
                for i in range(len(seq_ids)):
                    var seq_id = seq_ids[i]
                    # Update the sequence's completion token list
                    var seq = self.scheduler.seqs[seq_id].copy()
                    if finished_flags[i]:
                        # Decode completion
                        var completion_ids = seq.completion_token_ids()
                        var py_ids = Python.evaluate("[]")
                        for j in range(len(completion_ids)):
                            _ = py_ids.append(completion_ids[j])
                        var text = String(self.tokenizer.decode(py_ids, skip_special_tokens=True))
                        var prompt_idx = seq_id_to_prompt_idx[seq_id]
                        outputs[prompt_idx] = GenerationOutput(
                            prompts[prompt_idx],
                            completion_ids,
                            text,
                        )
                        _ = pbar.update(1)

        _ = pbar.close()
        return outputs^
