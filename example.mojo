"""Example: run Qwen3-0.6B inference with mojo-vllm.

Usage:
    cd mojo-vllm
    pixi run mojo run example.mojo

Requires the model at ~/huggingface/Qwen3-0.6B/ (same as nano-vllm example).
"""

from python import Python
from mojavllm.config import Config
from mojavllm.engine.llm_engine import LLMEngine
from mojavllm.sampling_params import SamplingParams


def main():
    var os = Python.import_module("os")
    var model_path = String(os.path.expanduser("~/huggingface/Qwen3-0.6B/"))

    print("Loading model from:", model_path)

    var config = Config(
        model=model_path,
        max_num_batched_tokens=4096,
        max_num_seqs=32,
        max_model_len=2048,
        memory_utilization=0.75,
    )

    var llm = LLMEngine(config)
    var tokenizer = Python.import_module("transformers").AutoTokenizer.from_pretrained(model_path)

    var prompts_py = Python.evaluate("[]")
    var raw_prompts = ["introduce yourself", "list all prime numbers within 100"]

    for i in range(len(raw_prompts)):
        var msg = Python.evaluate("[]")
        var msg_item = Python.evaluate("{}")
        msg_item["role"] = "user"
        msg_item["content"] = raw_prompts[i]
        _ = msg.append(msg_item)
        var formatted = tokenizer.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True
        )
        _ = prompts_py.append(formatted)

    var prompts = List[String]()
    var n = len(prompts_py)
    for i in range(n):
        prompts.append(String(prompts_py[i]))

    var sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    var outputs = llm.generate(prompts, sampling_params)

    for i in range(len(outputs)):
        print("\n---")
        print("Prompt:", prompts[i])
        print("Completion:", outputs[i].text)
