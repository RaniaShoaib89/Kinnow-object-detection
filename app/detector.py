"""Model wrapper: PIL image in, list of detections out."""
import threading
from pathlib import Path

from PIL import Image

SIZE = 640


def fit_black(image: Image.Image, size: int = SIZE):
    """Resize to fit a size x size square, padding with black.

    Roboflow prepared the training images this way ("Fit (black edges)").
    Ultralytics would pad with grey, which the model never saw in training.
    Returns the square image plus what is needed to map boxes back.
    """
    scale = size / max(image.size)
    w, h = (max(1, round(side * scale)) for side in image.size)
    left, top = (size - w) // 2, (size - h) // 2
    canvas = Image.new("RGB", (size, size))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    return canvas, scale, left, top


def box_to_original(box, scale, left, top, width, height):
    """Map x1,y1,x2,y2 from the padded square to original pixels."""
    x1, y1, x2, y2 = box
    clamp = lambda v, hi: round(min(max(v, 0), hi), 1)
    return [
        clamp((x1 - left) / scale, width),
        clamp((y1 - top) / scale, height),
        clamp((x2 - left) / scale, width),
        clamp((y2 - top) / scale, height),
    ]


class Detector:
    def __init__(self, weights: Path):
        from ultralytics import YOLO  # slow import, only needed with real weights

        self.model = YOLO(str(weights))
        # Use the size the model was trained at, which is stored in the weights.
        size = self.model.overrides.get("imgsz", SIZE)
        self.size = size if isinstance(size, int) else max(size)
        self.lock = threading.Lock()  # a YOLO object is not thread-safe
        self.model.predict(Image.new("RGB", (self.size, self.size)), imgsz=self.size, device="cpu", verbose=False)

    def predict(self, image: Image.Image, conf: float) -> list[dict]:
        square, scale, left, top = fit_black(image, self.size)
        with self.lock:
            result = self.model.predict(square, imgsz=self.size, conf=conf, device="cpu", verbose=False)[0]
        return [
            {
                "class": result.names[int(cls)],
                "confidence": round(float(score), 4),
                "box": box_to_original(box, scale, left, top, *image.size),
            }
            for box, score, cls in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
            )
        ]
