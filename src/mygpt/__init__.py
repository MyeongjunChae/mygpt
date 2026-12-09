"""mygpt — a readable, hackable GPT toolkit.

The package is split into small modules so each idea can be read on its own:

``config``      model shapes, presets and parameter accounting
``hardware``    device probing, memory estimates and auto-fit
``tokenizers``  character and BPE tokenizers
``model``       GPT-2 blocks and a modern Llama/DeepSeek-style stack
``data``        corpus reading, PDF/docx extraction, batching
``train``       pretraining loop
``posttrain``   SFT, DPO, reward models, GRPO and context extension
``rag``         dependency-free BM25 retrieval
``corpus``      large/messy folder to text pipeline
``web``         local web UI and JSON API
``cli``         the ``mygpt`` command
"""

from __future__ import annotations

__version__ = "0.2.0"

from .config import GPTConfig, PRESETS, param_count  # noqa: E402

__all__ = ["__version__", "GPT", "GPTConfig", "PRESETS", "param_count"]


def __getattr__(name: str):
    """Import the torch-backed model only when it is actually used.

    ``import mygpt`` used to pay the full PyTorch startup cost even for
    ``mygpt rag ask`` or ``mygpt corpus``.  Keeping ``GPT`` lazy makes those
    commands start in well under a second while ``from mygpt import GPT``
    continues to work unchanged.
    """

    if name == "GPT":
        from .model import GPT

        globals()["GPT"] = GPT
        return GPT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
