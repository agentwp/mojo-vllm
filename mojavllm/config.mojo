"""Inference engine configuration."""

from python import Python, PythonObject


struct Config(ImplicitlyCopyable, Movable):
    """Configuration for the mojo-vllm inference engine.

    Mirrors nanovllm/config.py. Scalar fields are extracted from the
    HuggingFace AutoConfig into Mojo primitives; the raw hf_config
    PythonObject is also retained for use by model construction.
    """

    # Model path
    var model: String

    # HuggingFace config object (PythonObject)
    var hf_config: PythonObject

    # Scheduler limits
    var max_num_batched_tokens: Int
    var max_num_seqs: Int
    var max_model_len: Int
    var memory_utilization: Float64

    # Device string ("mps", "cpu", "cuda")
    var device: String

    # End-of-sequence token ID (-1 until set from hf_config)
    var eos: Int

    # KV cache configuration
    var kvcache_block_size: Int
    var num_kvcache_blocks: Int  # -1 until allocated by ModelRunner

    # Extracted model architecture parameters (from hf_config)
    var num_hidden_layers: Int
    var num_attention_heads: Int
    var num_key_value_heads: Int
    var hidden_size: Int
    var intermediate_size: Int
    var vocab_size: Int
    var max_position_embeddings: Int
    var head_dim: Int
    var rope_theta: Float64

    fn __init__(
        out self,
        model: String,
        max_num_batched_tokens: Int = 16384,
        max_num_seqs: Int = 512,
        max_model_len: Int = 4096,
        memory_utilization: Float64 = 0.75,
        device: String = "auto",
        kvcache_block_size: Int = 256,
    ) raises:
        """Initialize Config, loading the HuggingFace model configuration.

        Args:
            model: Path to the model directory.
            max_num_batched_tokens: Maximum tokens in a single batch.
            max_num_seqs: Maximum concurrent sequences.
            max_model_len: Maximum sequence length.
            memory_utilization: Fraction of available memory to use for KV cache.
            device: Device to run on ("auto", "mps", "cpu", "cuda").
            kvcache_block_size: Number of tokens per KV cache block.
        """
        self.model = model
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.memory_utilization = memory_utilization
        self.kvcache_block_size = kvcache_block_size
        self.num_kvcache_blocks = -1
        self.eos = -1

        # Load HuggingFace config
        var transformers = Python.import_module("transformers")
        self.hf_config = transformers.AutoConfig.from_pretrained(model)

        # Extract architecture parameters
        self.num_hidden_layers = Int(py=self.hf_config.num_hidden_layers)
        self.num_attention_heads = Int(py=self.hf_config.num_attention_heads)
        self.num_key_value_heads = Int(py=self.hf_config.num_key_value_heads)
        self.hidden_size = Int(py=self.hf_config.hidden_size)
        self.intermediate_size = Int(py=self.hf_config.intermediate_size)
        self.vocab_size = Int(py=self.hf_config.vocab_size)
        self.max_position_embeddings = Int(py=self.hf_config.max_position_embeddings)
        var builtins = Python.import_module("builtins")
        # rope_theta: direct attribute on most configs; Qwen3 nests it in rope_parameters
        if Bool(py=builtins.hasattr(self.hf_config, "rope_theta")):
            self.rope_theta = Float64(py=self.hf_config.rope_theta)
        else:
            self.rope_theta = Float64(py=self.hf_config.rope_parameters.__getitem__("rope_theta"))

        # head_dim: use explicit field if present, else hidden_size // num_heads
        if builtins.hasattr(self.hf_config, "head_dim"):
            self.head_dim = Int(py=self.hf_config.head_dim)
        else:
            self.head_dim = self.hidden_size // self.num_attention_heads

        # Clamp max_model_len to model's maximum
        self.max_model_len = min(
            max_model_len, Int(py=self.hf_config.max_position_embeddings)
        )
        debug_assert(
            max_num_batched_tokens >= self.max_model_len,
            "max_num_batched_tokens must be >= max_model_len",
        )

        # Device selection
        if device == "auto":
            var torch = Python.import_module("torch")
            if Bool(py=torch.backends.mps.is_available()):
                self.device = "mps"
            elif Bool(py=torch.cuda.is_available()):
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
