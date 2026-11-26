import pytest

torch = pytest.importorskip("torch")

from divergence_meter.models.neural import CharacterCNN, SentenceStateLSTM, SparseFeatureMLP


def test_model_output_shapes():
    assert SparseFeatureMLP(20, [8, 4], 0.1)(torch.randn(3, 20)).shape == (3,)
    tokens = torch.randint(1, 20, (3, 24))
    lengths = torch.tensor([24, 20, 15])
    assert CharacterCNN(20, 8, 6, [3, 5], 0.1)(tokens, lengths).shape == (3,)
    tokens[1, 20:] = 0
    tokens[2, 15:] = 0
    model = SentenceStateLSTM(20, 8, 12, 2, 0.1)
    output = model(tokens, lengths)
    assert output.shape == (3,)
    assert torch.isfinite(output).all()
