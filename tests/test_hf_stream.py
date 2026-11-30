import os
import sys
import types
import unittest
from unittest import mock

from hf_stream import stream_dataset


class HuggingFaceStreamingTest(unittest.TestCase):
  def test_streams_records_and_uses_environment_token(self):
    rows = [{"id": 1}, {"id": 2}]
    loader = mock.Mock(return_value=iter(rows))
    datasets = types.SimpleNamespace(load_dataset=loader)

    with mock.patch.dict(sys.modules, {"datasets": datasets}), mock.patch.dict(
        os.environ, {"HF_TOKEN": "environment-token"}, clear=True
    ):
      stream = stream_dataset("org/dataset", split="validation")
      self.assertEqual(next(stream), {"id": 1})
      self.assertEqual(list(stream), [{"id": 2}])

    loader.assert_called_once_with(
        "org/dataset",
        name=None,
        split="validation",
        streaming=True,
        token="environment-token",
    )

  def test_explicit_token_overrides_environment_token(self):
    loader = mock.Mock(return_value=iter([{"text": "row"}]))
    datasets = types.SimpleNamespace(load_dataset=loader)

    with mock.patch.dict(sys.modules, {"datasets": datasets}), mock.patch.dict(
        os.environ, {"HF_TOKEN": "environment-token"}, clear=True
    ):
      self.assertEqual(
          list(stream_dataset(
              "org/dataset",
              name="subset",
              token="explicit-token",
              revision="main",
          )),
          [{"text": "row"}],
      )

    loader.assert_called_once_with(
        "org/dataset",
        name="subset",
        split="train",
        streaming=True,
        token="explicit-token",
        revision="main",
    )


if __name__ == "__main__":
  unittest.main()
