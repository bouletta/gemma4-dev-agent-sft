"""CPU regression checks for both selective loss implementations."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if __package__:
    from .supervision import Collator, load_dataset, shifted_targets
    from .train_lora_qlora_ddp import make_trainer
    from .train_lora_sft import make_sft_trainer
else:
    from supervision import Collator, load_dataset, shifted_targets
    from train_lora_qlora_ddp import make_trainer
    from train_lora_sft import make_sft_trainer


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
        self.layer = nn.Linear(8, 8)

    def forward(self, input_ids: Tensor, attention_mask: Tensor, use_cache: bool):
        tokens = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
        hidden = self.layer(tokens.cumsum(dim=1)).tanh()
        return SimpleNamespace(last_hidden_state=hidden)


class TinyLM(nn.Module):
    """Expose the two trainer interfaces with a shared input and output embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.model = Decoder()
        self.head = nn.Linear(8, 32, bias=False)
        self.head.weight = self.model.embedding.weight

    def get_output_embeddings(self) -> nn.Linear:
        return self.head

    def forward(self, input_ids, attention_mask, use_cache=False, logits_to_keep=None):
        hidden = self.model(input_ids, attention_mask, use_cache).last_hidden_state
        if logits_to_keep is not None:
            hidden = hidden.index_select(1, logits_to_keep)
        return SimpleNamespace(logits=self.head(hidden))


class SelectiveLossTest(unittest.TestCase):
    def check_mask(self, factory, supervised: list[int]) -> None:
        torch.manual_seed(19)
        reference = TinyLM()
        selective = deepcopy(reference)
        ids = [2, 5, 11, 3, 9, 13, 7, 4]
        labels = [token if i in supervised else -100 for i, token in enumerate(ids)]
        batch = Collator()([{"input_ids": ids, "labels": labels}])
        full = reference(batch["input_ids"], batch["attention_mask"]).logits
        expected = F.cross_entropy(
            full[0, :-1], batch["labels"][0, 1:], ignore_index=-100
        )
        expected.backward()

        projected = []
        selective.head.register_forward_hook(
            lambda _, args, output: projected.append(
                args[0].numel() // args[0].shape[-1]
            )
        )
        trainer = factory(object)()
        loss = trainer.compute_loss(selective, batch)
        loss.backward()
        self.assertEqual(projected, [len(supervised)])
        torch.testing.assert_close(loss, expected)
        for name, param in selective.named_parameters():
            torch.testing.assert_close(param.grad, reference.get_parameter(name).grad)

    def test_qlora_projection_and_gradients(self) -> None:
        for positions in ([1], [7], [2, 4, 7], list(range(1, 8))):
            with self.subTest(positions=positions):
                self.check_mask(make_trainer, positions)

    def test_decoder_projection_and_gradients(self) -> None:
        for positions in ([1], [7], [2, 4, 7], list(range(1, 8))):
            with self.subTest(positions=positions):
                self.check_mask(make_sft_trainer, positions)

    def test_first_token_alone_cannot_supply_a_next_token_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "No supervised"):
            shifted_targets(torch.tensor([[2, 3]]), torch.tensor([[2, -100]]))

    def test_batch_size_is_explicit(self) -> None:
        with self.assertRaisesRegex(ValueError, "one trajectory"):
            Collator()([{}, {}])

    def test_export_validation_and_length_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            row = {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(load_dataset(directory), [row])
            with self.assertRaisesRegex(ValueError, "No training examples"):
                load_dataset(directory, max_len=2)
            for labels in ([-100, 2], [-100, -100, -100], [-100, 1, 3]):
                row["labels"] = labels
                path.write_text(json.dumps(row), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_dataset(directory)


if __name__ == "__main__":
    unittest.main(verbosity=2)
