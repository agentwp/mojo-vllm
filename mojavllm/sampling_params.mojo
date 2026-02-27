"""Sampling parameters for text generation."""


struct SamplingParams(Copyable, Movable):
    """Configuration for token sampling during generation.

    Mirrors nanovllm/sampling_params.py.
    """

    var temperature: Float32
    """Sampling temperature. Higher = more random. Must be > 1e-10."""

    var max_tokens: Int
    """Maximum number of tokens to generate."""

    var ignore_eos: Bool
    """If True, continue generating past the end-of-sequence token."""

    fn __init__(
        out self,
        temperature: Float32 = 1.0,
        max_tokens: Int = 64,
        ignore_eos: Bool = False,
    ):
        debug_assert(temperature > 1e-10, "temperature must be > 1e-10")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos
