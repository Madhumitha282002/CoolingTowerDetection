import torch
from sr_model.transformer_sr import SimpleTransformerSR


def test_sr_preserves_scale():
    model = SimpleTransformerSR()
    lr = torch.rand(1, 3, 32, 32)
    sr = model(lr)
    assert sr.shape[2] == 32 * 4
    assert sr.shape[3] == 32 * 4
