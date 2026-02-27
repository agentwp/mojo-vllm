"""Token sampler using the Gumbel-Max trick.

Mirrors nanovllm/layers/sampler.py.
"""

from python import Python, PythonObject


fn sample(
    logits: PythonObject,
    temperatures: PythonObject,
) raises -> PythonObject:
    """Sample one token per row from `logits` using Gumbel-Max sampling.

    Steps:
      1. Scale logits by 1/temperature.
      2. Compute softmax probabilities.
      3. Divide by Gumbel noise (exponential random variable) and take argmax.
         This is equivalent to categorical sampling.

    Args:
        logits: [num_seqs, vocab_size] float32 logits.
        temperatures: [num_seqs] float32 temperature values.

    Returns:
        [num_seqs] int64 sampled token IDs.
    """
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    var scaled = logits.float().__truediv__(temperatures.unsqueeze(1))
    var probs = F.softmax(scaled, dim=-1)

    # Gumbel-Max: probs / exp(-exp(uniform)) = probs / exponential(1)
    var noise = torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
    var token_ids = probs.__truediv__(noise).argmax(dim=-1)
    return token_ids


struct Sampler(Copyable, Movable):
    """Stateless sampler — wraps the `sample` free function."""

    fn __init__(out self):
        pass

    fn forward(
        self,
        logits: PythonObject,
        temperatures: PythonObject,
    ) raises -> PythonObject:
        return sample(logits, temperatures)
