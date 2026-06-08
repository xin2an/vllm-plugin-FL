# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.11.0/examples/offline_inference/basic/basic.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

#os.environ["VLLM_PLUGINS"] = ""
#os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

from vllm import LLM, SamplingParams

os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

MODEL_PATH = "/workspace/Qwen3.6-35B-A3B"
ENABLE_MTP = 0

if __name__ == "__main__":
    prompts = [
       # "Introduce yourself, please",
        "test " * 1024,
    ]

    # Create a sampling params object.
    sampling_params = SamplingParams(max_tokens=100, temperature=0.0)
    speculative_config = None
    if ENABLE_MTP:
        speculative_config = {
            "method": "mtp",
            "num_speculative_tokens": 1,
        }

    # Create an LLM.
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        max_model_len = 8192,
        gpu_memory_utilization = 0.95,
        enforce_eager=False,
        speculative_config=speculative_config,
        disable_custom_all_reduce=True
    )

    # Generate texts from the prompts.
    outputs = llm.generate(prompts, sampling_params)

    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
