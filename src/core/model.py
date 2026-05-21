"""Shared local LLM interface via llama.cpp."""

import logging
import os
import sys

from llama_cpp import Llama

logger = logging.getLogger(__name__)


def _suppress_llama_warnings():
    """Temporarily suppress llama.cpp stderr warnings."""
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        old_stderr_fd = os.dup(2)
        os.dup2(devnull_fd, 2)
        return old_stderr_fd, devnull_fd
    except Exception:
        return None, None


def _restore_stderr(fds):
    """Restore stderr after model loading."""
    old_stderr_fd, devnull_fd = fds
    if old_stderr_fd is not None:
        os.dup2(old_stderr_fd, 2)
        os.close(old_stderr_fd)
    if devnull_fd is not None:
        os.close(devnull_fd)


def load_model(model_path: str, n_ctx: int = 8192, n_gpu_layers: int = -1) -> Llama:
    """Load a GGUF model with llama.cpp."""
    fds = _suppress_llama_warnings()
    try:
        llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
    finally:
        _restore_stderr(fds)
    return llm


def query_model(
    llm: Llama,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.3,
) -> str:
    """Query the local model with system and user prompts.

    Args:
        llm: Loaded Llama instance.
        system_prompt: System message.
        user_prompt: User message.
        max_tokens: Maximum response tokens.
        temperature: Sampling temperature.

    Returns:
        Model response text.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    result = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    return result["choices"][0]["message"]["content"].strip()
