import torch
from sr_model.transformer_sr import SimpleTransformerSR
from detector.yolo_wrapper import YOLOWrapper
from pipeline.sr_yolo_pipeline import SRYOLOPipeline


def test_detection_target_both_outputs():
    sr = SimpleTransformerSR()
    det = YOLOWrapper()
    pipe = SRYOLOPipeline(sr, det, detection_target="both")

    lr = torch.rand(1, 3, 32, 32)
    hr = torch.rand(1, 3, 128, 128)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]), "labels": torch.tensor([0])}]
    out = pipe(lr, hr, targets)
    assert out["preds"] is not None
    assert isinstance(out["preds"], dict)
