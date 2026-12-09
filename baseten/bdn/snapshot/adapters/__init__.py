"""Snapshot hooks for stock inference servers, written and kept up by Baseten.

A custom server that runs one of these servers starts it through the matching
module, with the same arguments, and gets pause and resume with no code of its
own. :mod:`baseten.bdn.snapshot.adapters.vllm` runs vLLM.
"""
