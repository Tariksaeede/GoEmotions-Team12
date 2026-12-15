"""Check the local Transformer stack without fetching data or weights."""

import sklearn
import torch
import transformers
from transformers import DistilBertConfig, DistilBertForSequenceClassification


def main():
    print(
        "torch",
        torch.__version__,
        "transformers",
        transformers.__version__,
        "scikit-learn",
        sklearn.__version__,
    )
    config = DistilBertConfig(
        vocab_size=32,
        dim=16,
        hidden_dim=32,
        n_heads=2,
        n_layers=1,
        num_labels=28,
        problem_type="multi_label_classification",
    )
    model = DistilBertForSequenceClassification(config)
    output = model(
        input_ids=torch.ones(2, 8, dtype=torch.long), labels=torch.zeros(2, 28)
    )
    output.loss.backward()
    assert output.logits.shape == (2, 28) and torch.isfinite(output.loss)
    print("DistilBERT forward and backward passes succeeded.")


if __name__ == "__main__":
    main()
