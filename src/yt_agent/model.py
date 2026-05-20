"""Local LLM interface via llama.cpp."""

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


def query_model(llm: Llama, prompt: str, context: str, max_tokens: int = 1024) -> str:
    """Query the local model with a prompt and context.

    Args:
        llm: Loaded Llama instance.
        prompt: User question.
        context: Video transcript chunk(s) as context.
        max_tokens: Maximum response tokens.

    Returns:
        Model response text.
    """
    system_msg = (
        "You are a helpful assistant answering questions about a YouTube video. "
        "Base your answer only on the provided transcript context. "
        "If the answer is not in the context, say so."
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {prompt}"},
    ]

    result = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.3,
    )

    return result["choices"][0]["message"]["content"].strip()
