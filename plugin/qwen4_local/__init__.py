"""Qwen4's tokenizer and processor as ordinary local code, so the server runs without --trust-remote-code.

The three modules beside this file are byte-for-byte copies of the Python files in the checkpoint
(SHA256SUMS in the recipe pins them; start.sh refuses to start if they differ). vLLM calls register()
at start-up through the `vllm.general_plugins` entry point in qwen4_local-1.0.dist-info. Once the
classes are registered under the names the checkpoint's configs ask for, transformers uses them and
never loads code from the model folder.
"""

from __future__ import annotations


def register() -> None:
    from transformers import AutoProcessor, AutoTokenizer, PretrainedConfig

    from .processing_qwen4 import Qwen4VLProcessor
    from .tokenization_qwen4 import Qwen4Tokenizer

    class Qwen4LocalConfig(PretrainedConfig):
        # A key for the two registries only; no config of this type is ever loaded.
        model_type = "qwen4_local_recipe"

    AutoTokenizer.register(Qwen4LocalConfig, slow_tokenizer_class=Qwen4Tokenizer, exist_ok=True)
    AutoProcessor.register(Qwen4LocalConfig, Qwen4VLProcessor, exist_ok=True)
