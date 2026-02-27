"""Public LLM interface.

Mirrors nanovllm/llm.py — simply re-exports LLMEngine as LLM.
"""

from mojavllm.config import Config
from mojavllm.engine.llm_engine import GenerationOutput, LLMEngine
from mojavllm.sampling_params import SamplingParams


alias LLM = LLMEngine
