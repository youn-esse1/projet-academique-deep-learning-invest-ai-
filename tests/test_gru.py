import torch
from src.ml.gru_model import GRUModel


def test_gru_shape():
    model = GRUModel()
    with torch.no_grad():
        result = model(torch.randn(4, 30, 1))
    assert result.shape == (4, 1)
