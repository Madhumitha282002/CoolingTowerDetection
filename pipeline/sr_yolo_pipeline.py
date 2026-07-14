"""Pipeline module: runs SR -> YOLO and computes combined loss.
Total loss = w_sr * L_sr + w_det * L_det
SR receives detection gradients (no detach), enabling joint training.
"""
import torch
import torch.nn as nn


class SRYOLOPipeline(nn.Module):
    def __init__(self, sr_model, detector, sr_loss_fn=None, w_sr=1.0, w_det=1.0, detection_target="sr_output"):
        super().__init__()
        self.sr = sr_model
        self.detector = detector
        self.w_sr = w_sr
        self.w_det = w_det
        self.sr_loss_fn = sr_loss_fn if sr_loss_fn is not None else nn.L1Loss()
        self.detection_target = detection_target

    def _scale_targets(self, targets, from_size, to_size):
        if from_size == to_size:
            return targets
        w_from, h_from = from_size
        w_to, h_to = to_size
        scale_x = float(w_to) / float(w_from)
        scale_y = float(h_to) / float(h_from)
        scaled = []
        for t in targets:
            boxes = t["boxes"]
            if boxes.numel() == 0:
                scaled.append(t)
                continue
            scaled_boxes = boxes.clone()
            scaled_boxes[:, 0] *= scale_x
            scaled_boxes[:, 2] *= scale_x
            scaled_boxes[:, 1] *= scale_y
            scaled_boxes[:, 3] *= scale_y
            scaled.append({"boxes": scaled_boxes, "labels": t["labels"]})
        return scaled

    def forward(self, lr, hr, targets=None, compute_det=True):
        # lr: B,C,h,w ; hr: B,C,h*4,w*4
        sr_out = self.sr(lr)
        # SR pixel-wise loss
        sr_loss = self.sr_loss_fn(sr_out, hr)

        # Detector expects inputs in same scale as hr; ensure inputs normalized appropriately
        # For simplicity assume detector accepts images in [0,1] and hr scale
        if compute_det:
            # Keep detector in fp32 and disable autocast to avoid dtype mismatch under AMP.
            preds = None
            det_loss = torch.tensor(0.0, device=sr_out.device)
            det_weight = self.w_det
            with torch.cuda.amp.autocast(enabled=False):
                if self.detection_target == "sr_output":
                    sr_for_det = sr_out.float() if sr_out.dtype != torch.float32 else sr_out
                    sr_for_det = sr_for_det.clamp(0.0, 1.0)
                    det_loss, preds = self.detector.forward(sr_for_det, targets)
                elif self.detection_target == "lr_input":
                    lr_for_det = lr.float() if lr.dtype != torch.float32 else lr
                    lr_for_det = lr_for_det.clamp(0.0, 1.0)
                    if targets is not None:
                        targets = self._scale_targets(targets, (hr.shape[3], hr.shape[2]), (lr.shape[3], lr.shape[2]))
                    det_loss, preds = self.detector.forward(lr_for_det, targets)
                elif self.detection_target == "both":
                    sr_for_det = sr_out.float() if sr_out.dtype != torch.float32 else sr_out
                    sr_for_det = sr_for_det.clamp(0.0, 1.0)
                    lr_for_det = lr.float() if lr.dtype != torch.float32 else lr
                    lr_for_det = lr_for_det.clamp(0.0, 1.0)
                    det_loss_sr, preds_sr = self.detector.forward(sr_for_det, targets)
                    lr_targets = targets
                    if targets is not None:
                        lr_targets = self._scale_targets(targets, (hr.shape[3], hr.shape[2]), (lr.shape[3], lr.shape[2]))
                    det_loss_lr, preds_lr = self.detector.forward(lr_for_det, lr_targets)
                    det_loss = 0.5 * (det_loss_sr + det_loss_lr)
                    preds = {"sr": preds_sr, "lr": preds_lr}
                else:
                    raise ValueError(f"Unsupported detection_target: {self.detection_target}")
        else:
            det_loss = torch.tensor(0.0, device=sr_out.device)
            preds = None
            det_weight = 0.0

        total_loss = self.w_sr * sr_loss + det_weight * det_loss
        return {
            "loss": total_loss,
            "sr_loss": sr_loss.detach() if isinstance(sr_loss, torch.Tensor) else sr_loss,
            "det_loss": det_loss.detach() if isinstance(det_loss, torch.Tensor) else det_loss,
            "preds": preds,
            "sr": sr_out
        }


if __name__ == '__main__':
    import torch
    from sr_model.transformer_sr import SimpleTransformerSR
    from detector.yolo_wrapper import YOLOWrapper

    sr = SimpleTransformerSR()
    det = YOLOWrapper()
    pipe = SRYOLOPipeline(sr, det)

    lr = torch.rand(2, 3, 32, 32)
    hr = torch.rand(2, 3, 128, 128)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]), "labels": torch.tensor([0])}, {"boxes": torch.zeros((0,4)), "labels": torch.zeros((0,), dtype=torch.int64)}]
    out = pipe(lr, hr, targets)
    print(out["loss"].item(), out["sr"].shape)
