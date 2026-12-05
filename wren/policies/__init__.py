"""Registry of student policy types. Add new backends here.

Backends are imported lazily, so listing them doesn't load PyTorch.
"""
from __future__ import annotations

import importlib

from .base import Policy, PolicyBackend

# name -> (module, class)
REGISTRY: dict[str, tuple[str, str]] = {
    "act": ("wren.policies.act", "ACTBackend"),
    "pi05": ("wren.policies.pi05", "Pi05Backend"),
}

INFO = {
    "act": {"label": "ACT", "trains_locally": True,
            "description": "Action Chunking with Transformers. Small (about 8M parameters), trains on this Mac."},
    "pi05": {"label": "π0.5 (remote)", "trains_locally": False,
             "description": "Physical Intelligence's VLA. Fine-tune on a GPU machine with openpi; this app connects to its policy server."},
}


def get_backend(name: str) -> PolicyBackend:
    if name not in REGISTRY:
        raise KeyError(f"Unknown policy '{name}'. Available: {sorted(REGISTRY)}")
    mod, cls = REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)()


def list_backends() -> list[dict]:
    return [{"name": n, **INFO.get(n, {"label": n, "trains_locally": True, "description": ""})} for n in REGISTRY]


__all__ = ["Policy", "PolicyBackend", "get_backend", "list_backends", "REGISTRY", "INFO"]
