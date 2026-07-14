"""Wrapper for Ultralytics YOLO_v26 or a Dummy detector for CI.
Provides a unified interface: forward(images, targets) -> (det_loss, preds)
- images: Tensor (B, C, H, W) in range [0,1]
- targets: list of dicts per image with 'boxes' (N,4 xyxy HR pixels), 'labels'
"""
import os
import torch
import torch.nn as nn


class DummyDetector(nn.Module):
    def __init__(self, in_ch=3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.box_head = nn.Linear(16, 4)  # predict one box per image in normalized xywh
        self.cls_head = nn.Linear(16, 1)  # single class

    def forward(self, images, targets=None):
        # images: B,C,H,W
        B = images.size(0)
        feats = self.backbone(images)
        box_pred = self.box_head(feats)  # B,4 (normalized cx,cy,w,h)
        cls_logit = self.cls_head(feats).squeeze(1)  # B

        preds = []
        for b in range(B):
            cx, cy, w, h = box_pred[b].tolist()
            preds.append({
                "boxes": torch.tensor([[cx, cy, w, h]]),
                "scores": torch.tensor([torch.sigmoid(cls_logit[b]).item()]),
                "labels": torch.tensor([0])
            })

        det_loss = torch.tensor(0.0, requires_grad=True)
        if targets is not None:
            # Compute simple L1 loss between predicted box center and mean gt center (normalized by image size)
            loss = 0.0
            count = 0
            for b in range(B):
                gt_boxes = targets[b]["boxes"] if "boxes" in targets[b] else None
                if gt_boxes is None or gt_boxes.numel() == 0:
                    continue
                # convert gt to normalized cx,cy,w,h using image size in targets? Assume they are in HR pixels and images passed are HR-sized
                # For MVP, assume images are HR size and normalized to 0..1 by dividing by H/W earlier in pipeline
                gt = gt_boxes
                # average center
                x1 = gt[:, 0]
                y1 = gt[:, 1]
                x2 = gt[:, 2]
                y2 = gt[:, 3]
                cx_gt = ((x1 + x2) / 2.0).mean()
                cy_gt = ((y1 + y2) / 2.0).mean()
                # normalize by image width/height obtained from images tensor
                _, _, H, W = images.shape
                cx_gt_n = cx_gt / W
                cy_gt_n = cy_gt / H
                pred_cx = box_pred[b, 0]
                pred_cy = box_pred[b, 1]
                loss = loss + torch.abs(pred_cx - cx_gt_n) + torch.abs(pred_cy - cy_gt_n)
                count += 1
            if count > 0:
                det_loss = loss / count
            else:
                det_loss = torch.tensor(0.0, requires_grad=True)
        return det_loss, preds


import warnings

class YOLOWrapper:
    def __init__(self, model_cfg=None, device='cpu', anchors=None):
        self.device = device
        self.ultralytics_available = False
        self.model = None
        self.anchors = anchors
        self.load_error = None
        try:
            if model_cfg is not None:
                # Allow full checkpoint deserialization for trusted local weights.
                os.environ.setdefault("TORCH_LOAD_WEIGHTS_ONLY", "0")
            from ultralytics import YOLO
            if model_cfg is not None:
                import torch
                original_torch_load = torch.load
                def _torch_load_no_weights_only(*args, **kwargs):
                    if "weights_only" not in kwargs:
                        kwargs["weights_only"] = False
                    return original_torch_load(*args, **kwargs)
                try:
                    from ultralytics.nn.tasks import DetectionModel
                    from torch.serialization import add_safe_globals, safe_globals
                    add_safe_globals([DetectionModel])
                    torch.load = _torch_load_no_weights_only
                    with safe_globals([DetectionModel]):
                        self.model = YOLO(model_cfg)
                except Exception:
                    # Fallback: try to load without safe globals if unavailable
                    torch.load = _torch_load_no_weights_only
                    self.model = YOLO(model_cfg)
                finally:
                    torch.load = original_torch_load
                self.ultralytics_available = True
            else:
                # user didn't provide a model_cfg; fall back to Dummy
                self.ultralytics_available = False
        except Exception as exc:
            self.ultralytics_available = False
            self.model = None
            self.load_error = exc

        if not self.ultralytics_available:
            # fallback to DummyDetector
            self.model = DummyDetector()

    def to(self, device):
        self.device = device
        try:
            self.model.to(device)
        except Exception:
            pass
        return self

    def train(self):
        try:
            self.model.train()
        except Exception:
            pass

    def eval(self):
        try:
            self.model.eval()
        except Exception:
            pass

    def _try_ultralytics_loss(self, images, targets):
        """Attempt to compute detection loss using Ultralytics model internals.
        This is best-effort: different ultralytics versions expose different APIs.
        Returns: loss tensor if successful, else raises Exception.
        """
        if not hasattr(self.model, "model"):
            raise RuntimeError("Ultralytics model missing core model for loss computation.")

        core = self.model.model
        if isinstance(getattr(core, "args", None), dict):
            from types import SimpleNamespace
            args = dict(core.args)
            args.setdefault("box", 7.5)
            args.setdefault("cls", 0.5)
            args.setdefault("dfl", 1.5)
            core.args = SimpleNamespace(**args)
        loss_fn = getattr(core, "loss", None)
        if not callable(loss_fn):
            raise RuntimeError("Ultralytics core model does not expose a callable loss(batch, preds=None).")

        batch = self._build_ultralytics_batch(images, targets)
        loss_out = loss_fn(batch)
        if isinstance(loss_out, tuple):
            loss_out = loss_out[0]
        if isinstance(loss_out, (int, float)):
            return torch.tensor(float(loss_out), requires_grad=True, device=images.device)
        if torch.is_tensor(loss_out):
            return loss_out
        raise RuntimeError("Ultralytics loss returned unsupported type.")

    def _build_ultralytics_batch(self, images, targets):
        # Build a minimal batch dict compatible with ultralytics v8+ loss
        device = images.device
        batch_idx = []
        cls = []
        bboxes = []
        _, _, H, W = images.shape

        if targets is None:
            targets = []

        for i, t in enumerate(targets):
            boxes = t.get("boxes") if isinstance(t, dict) else None
            labels = t.get("labels") if isinstance(t, dict) else None
            if boxes is None or boxes.numel() == 0:
                continue
            if labels is None or labels.numel() == 0:
                labels = torch.zeros((boxes.shape[0],), dtype=torch.int64, device=boxes.device)

            for box, lab in zip(boxes, labels):
                x1, y1, x2, y2 = box.tolist()
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                bw = max(x2 - x1, 0.0)
                bh = max(y2 - y1, 0.0)
                batch_idx.append(i)
                cls.append(int(lab))
                bboxes.append([cx / W, cy / H, bw / W, bh / H])

        if bboxes:
            batch_idx_t = torch.tensor(batch_idx, dtype=torch.int64, device=device)
            cls_t = torch.tensor(cls, dtype=torch.float32, device=device)
            bboxes_t = torch.tensor(bboxes, dtype=torch.float32, device=device)
        else:
            batch_idx_t = torch.zeros((0,), dtype=torch.int64, device=device)
            cls_t = torch.zeros((0,), dtype=torch.float32, device=device)
            bboxes_t = torch.zeros((0, 4), dtype=torch.float32, device=device)

        return {
            "img": images,
            "batch_idx": batch_idx_t,
            "cls": cls_t,
            "bboxes": bboxes_t,
        }

    def forward(self, images, targets=None):
        # images in range [0,1]
        # targets: list of dicts
        if self.ultralytics_available:
            # Try to compute a training loss via ultralytics internals
            try:
                det_loss = self._try_ultralytics_loss(images, targets)
                # For predictions, run inference
                preds_raw = self.model(images, verbose=False)
                # Convert to a consistent preds format if needed
                preds = []
                # ultralytics returns a Results object; extract tensors in expected shapes
                for r in preds_raw:
                    boxes_t = torch.zeros((0, 4), dtype=torch.float32)
                    scores_t = torch.zeros((0,), dtype=torch.float32)
                    labels_t = torch.zeros((0,), dtype=torch.int64)
                    try:
                        if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
                            boxes_t = r.boxes.xyxy.detach().float().cpu()
                            scores_t = r.boxes.conf.detach().float().cpu()
                            labels_t = r.boxes.cls.detach().to(dtype=torch.int64).cpu()
                    except Exception:
                        pass
                    preds.append({"boxes": boxes_t, "scores": scores_t, "labels": labels_t})
                return det_loss, preds
            except Exception as e:
                warnings.warn(
                    "Ultralytics integration failed at runtime for loss computation; "
                    "continuing with zero det_loss and YOLO inference only. "
                    f"Error: {e}"
                )
                det_loss = torch.tensor(0.0, requires_grad=True, device=images.device)
                try:
                    preds_raw = self.model(images, verbose=False)
                except Exception as infer_exc:
                    raise RuntimeError(
                        "Ultralytics inference failed after loss computation failed. "
                        f"Error: {infer_exc}"
                    ) from infer_exc
                preds = []
                for r in preds_raw:
                    boxes_t = torch.zeros((0, 4), dtype=torch.float32)
                    scores_t = torch.zeros((0,), dtype=torch.float32)
                    labels_t = torch.zeros((0,), dtype=torch.int64)
                    try:
                        if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
                            boxes_t = r.boxes.xyxy.detach().float().cpu()
                            scores_t = r.boxes.conf.detach().float().cpu()
                            labels_t = r.boxes.cls.detach().to(dtype=torch.int64).cpu()
                    except Exception:
                        pass
                    preds.append({"boxes": boxes_t, "scores": scores_t, "labels": labels_t})
                return det_loss, preds
        else:
            return self.model(images, targets)


if __name__ == '__main__':
    import torch
    det = YOLOWrapper()
    imgs = torch.rand(2, 3, 128, 128)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]), "labels": torch.tensor([0])}, {"boxes": torch.zeros((0,4)), "labels": torch.zeros((0,), dtype=torch.int64)}]
    l, p = det.forward(imgs, targets)
    print(l, p)
