"""Streaming access to Hugging Face datasets, separate from the task harness."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any


def stream_dataset(
    path: str,
    split: str = "train",
    name: str | None = None,
    token: str | None = None,
    **load_options: Any,
) -> Iterator[dict[str, Any]]:
  """Yields dataset records from the Hugging Face Hub without downloading all.

  Set ``HF_TOKEN`` in the environment for gated or private datasets. ``token``
  overrides that environment variable. Additional options are passed to
  ``datasets.load_dataset``.
  """
  from datasets import load_dataset

  dataset = load_dataset(
      path,
      name=name,
      split=split,
      streaming=True,
      token=token or os.environ.get("HF_TOKEN"),
      **load_options,
  )
  yield from dataset
