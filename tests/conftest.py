"""Shared fixtures for all tests."""

from pathlib import Path

import pytest


@pytest.fixture
def sample_transcript():
    return (
        "Welcome to this video about machine learning. "
        "Today we'll explore how neural networks work. "
        "First, let's understand the basic building blocks. "
        "A neuron takes multiple inputs and produces an output. "
        "The weights determine the strength of each connection. "
        "Activation functions add non-linearity to the network. "
        "Common activation functions include ReLU and sigmoid. "
        "Backpropagation is used to train the network. "
        "It calculates gradients using the chain rule. "
        "With enough data, deep networks can learn complex patterns. "
        "This has led to breakthroughs in computer vision and NLP. "
        "Thanks for watching!"
    )


@pytest.fixture
def temp_session_dir(tmp_path: Path) -> Path:
    d = tmp_path / ".research_sessions"
    d.mkdir()
    return d
