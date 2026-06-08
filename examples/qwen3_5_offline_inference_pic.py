# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.11.0/examples/offline_inference/basic/basic.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
#os.environ["VLLM_PLUGINS"] = ""

from PIL import Image
from vllm import LLM, SamplingParams

os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

MODEL_PATH = os.getenv("MODEL_PATH", "/workspace/Qwen3.6-35B-A3B")
IMAGE_PATH = os.getenv("IMAGE_PATH", "/workspace/pic/car.png")
QUESTION = os.getenv("QUESTION", "Please describe the image.")

if __name__ == "__main__":
    image = Image.open(IMAGE_PATH).convert("RGB")
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        f"<|vision_start|><|image_pad|><|vision_end|>{QUESTION}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    inputs = [
        {
            "prompt": prompt,
            "multi_modal_data": {"image": image},
        },
    ]

    # Create a sampling params object.
    sampling_params = SamplingParams(max_tokens=128, temperature=0.0)
    # Create an LLM.
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        enforce_eager=False,
        limit_mm_per_prompt={"image": 1},
        disable_custom_all_reduce = True,
    )

    # Generate texts from the prompts.
    outputs = llm.generate(inputs, sampling_params)

    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
