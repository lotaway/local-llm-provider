import types

import torch

from infrastructure.inference.transformers_engine import TransformersEngineAdapter


class FakeModel:
    def __init__(self):
        self.device = "cpu"
        self.config = types.SimpleNamespace(use_cache=False)


class FakeTokenizer:
    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(int(token_id)) for token_id in token_ids)


def test_stopping_criteria_only_inspects_generated_tokens():
    adapter = TransformersEngineAdapter(FakeModel(), FakeTokenizer(), "fake-model")

    criteria = adapter._create_stopping_criteria(["STOP"], prompt_length=3)

    prompt = [1, 2, 3]
    stop_tokens = [ord(c) for c in "STOP"]
    assert criteria(torch.tensor([prompt + stop_tokens]), None)
    assert not criteria(torch.tensor([prompt + stop_tokens[:2]]), None)
