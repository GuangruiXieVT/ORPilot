"""Offline regression tests for NLP4LP dataset loading."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from orpilot.benchmark.loader_hf import load_nlp4lp_cases


@pytest.mark.parametrize("split", [None, "validation"])
def test_nlp4lp_split(monkeypatch, split):
    load_dataset = Mock(return_value=[
        {"description": "Maximize x subject to x <= 2.", "answer": 2},
    ])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    kwargs = {} if split is None else {"split": split}
    cases = load_nlp4lp_cases(token="test-token", **kwargs)
    expected_split = "train" if split is None else split
    load_dataset.assert_called_once_with(
        "udell-lab/NLP4LP", split=expected_split, token="test-token"
    )
    assert len(cases) == 1
    assert cases[0].source == f"udell-lab/NLP4LP/{expected_split}"
    assert cases[0].expected_objective == 2
