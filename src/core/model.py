"""Shared local LLM interface via llama.cpp."""

from llama_cpp import Llama


def load_model(model_path: str, n_ctx: int = 8192, n_gpu_layers: int = -1) -> Llama:
    """Load a GGUF model with llama.cpp.

    Args:
        model_path: Path to the .gguf model file.
        n_ctx: Context window size.
        n_gpu_layers: Number of layers to offload to GPU (-1 = all).

    Returns:
        Loaded Llama instance.
    """
    return Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )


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
