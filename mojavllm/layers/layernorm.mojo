"""RMS Layer Normalization.

Mirrors nanovllm/layers/layernorm.py.
Compute is delegated to torch via Python interop (runs on MPS on Apple Silicon).
"""

from python import Python, PythonObject


struct RMSNorm(Copyable, Movable):
    """Root Mean Square Layer Normalization.

    Two forward variants:
      - forward(x) -> normalized x
      - forward(x, residual) -> (normalized x, updated residual)  [fused add-norm]
    """

    var weight: PythonObject
    """Learnable scale parameter, shape [hidden_size], torch.Tensor."""

    var eps: Float64
    """Small epsilon for numerical stability."""

    fn __init__(out self, weight: PythonObject, eps: Float64 = 1e-6) raises:
        self.weight = weight
        self.eps = eps

    fn forward(self, x: PythonObject) raises -> PythonObject:
        """Apply RMS normalization to `x`.

        Args:
            x: Input tensor, shape [..., hidden_size].

        Returns:
            Normalized tensor of the same shape and dtype.
        """
        var torch = Python.import_module("torch")
        var orig_dtype = x.dtype
        var xf = x.float()
        var var_ = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf.__mul__(torch.rsqrt(var_.__add__(self.eps)))
        return xf.to(orig_dtype).__mul__(self.weight)

    fn forward_with_residual(
        self, x: PythonObject, residual: PythonObject
    ) raises -> Tuple[PythonObject, PythonObject]:
        """Fused add-residual + RMS normalization.

        Computes: new_residual = x + residual; output = rms_norm(new_residual)

        Args:
            x: Input tensor.
            residual: Residual tensor to add before normalizing.

        Returns:
            (normalized_output, updated_residual) both same shape as inputs.
        """
        var torch = Python.import_module("torch")
        var orig_dtype = x.dtype
        var xf = x.float().__add__(residual.float())
        var new_residual = xf.to(orig_dtype)
        var var_ = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf.__mul__(torch.rsqrt(var_.__add__(self.eps)))
        var output = xf.to(orig_dtype).__mul__(self.weight)
        return Tuple(output, new_residual)
