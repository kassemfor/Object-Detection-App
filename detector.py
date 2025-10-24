import io
from typing import List, Dict, Union
import torch
from PIL import Image, ImageDraw
import torchvision.transforms as T


class Detector:
    """Wrapper around torchvision detection models.

    Defaults to a lightweight SSD (`ssdlite320_mobilenet_v3_large`) for fast PoC runs.
    Use `model_name` to pick a different supported model and `pretrained` to control
    whether pretrained weights are loaded (set `pretrained=False` for quick smoke tests).
    """

    def __init__(self, device=None, threshold=0.5, model_name: str = 'ssdlite320_mobilenet_v3_large', pretrained: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        self.model_name = None
        self.model = None
        self.pretrained = pretrained

        # Transforms
        self.transform = T.Compose([T.ToTensor()])

        # Load initial model (default to a faster SSD model for live detection)
        self.set_model(model_name, pretrained=pretrained)

        # Minimal COCO category names (1..90). For full mapping, provide a complete list.
        self.CATEGORIES = [
            '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
            'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
            'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet',
            'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]

    def _load_image(self, image_bytes: bytes):
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self.transform(img).to(self.device)

    def _build_model(self, model_name: str, pretrained: bool = True):
        """Internal: build and return a detection model by name."""
        try:
            from torchvision.models import detection
        except Exception as e:
            raise ImportError("torchvision detection models are required. Install 'torchvision'.") from e

        # Choose constructor
        if model_name == 'ssdlite320_mobilenet_v3_large':
            try:
                from torchvision.models.detection import ssdlite320_mobilenet_v3_large as model_ctor
            except Exception:
                model_ctor = detection.ssdlite320_mobilenet_v3_large
        elif model_name == 'fasterrcnn_resnet50_fpn':
            try:
                from torchvision.models.detection import fasterrcnn_resnet50_fpn as model_ctor
            except Exception:
                model_ctor = detection.fasterrcnn_resnet50_fpn
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        model = model_ctor(pretrained=pretrained)
        model.to(self.device)
        model.eval()
        return model

    def set_model(self, model_name: str, pretrained: bool = None):
        """Switch the underlying model. This will load the requested model into memory.

        Note: loading a model can be slow. Prefer selecting a model once per session rather
        than on every request.
        """
        if pretrained is None:
            pretrained = self.pretrained

        if self.model_name == model_name and self.model is not None:
            # nothing to do
            return

        # load model
        self.model = self._build_model(model_name, pretrained=pretrained)
        self.model_name = model_name

    def predict_bytes(self, image_bytes: bytes):
        """Run detection on raw image bytes. Returns list of detections above threshold.

        Each detection is a dict: {label, score, bbox}
        bbox is [x1, y1, x2, y2]
        """
        img_t = self._load_image(image_bytes)
        with torch.no_grad():
            outputs = self.model([img_t])

        outputs = outputs[0]
        scores = outputs.get('scores').cpu()
        labels = outputs.get('labels').cpu()
        boxes = outputs.get('boxes').cpu()

        results = []
        for score, label, box in zip(scores, labels, boxes):
            if score.item() < self.threshold:
                continue
            label_idx = int(label.item())
            name = self.CATEGORIES[label_idx] if label_idx < len(self.CATEGORIES) else str(label_idx)
            results.append({
                'label': name,
                'score': float(score.item()),
                'bbox': [float(x) for x in box.tolist()]
            })

        return results

    def draw_detections(
        self, 
        image_bytes: bytes, 
        detections: List[Dict[str, Union[str, float, List[float]]]], 
        style: Dict = None
    ) -> Image.Image:
        """Draw detection boxes and labels on the image with custom styles.
        
        Args:
            image_bytes: Raw image bytes
            detections: List of detections from predict_bytes
            style: Optional style configuration:
                {
                    'box_width': int,          # Width of bounding box lines
                    'text_size': int,          # Size of label text
                    'text_offset': (int, int), # (x,y) offset for label position
                    'text_background': bool,   # Add background behind text
                    'colors': {                # Custom colors per class
                        'person': (R,G,B),
                        'car': (R,G,B),
                        ...
                    },
                    'default_color': (R,G,B),  # Color for unknown classes
                    'show_score': bool,        # Include confidence score
                }
            
        Returns:
            PIL Image with boxes and labels drawn
        """
        # Default style settings
        default_style = {
            'box_width': 3,
            'text_size': 16,
            'text_offset': (4, 4),
            'text_background': True,
            'colors': {
                'person': (255, 50, 50),    # Red
                'car': (50, 50, 255),       # Blue
                'dog': (50, 255, 50),       # Green
                'cat': (255, 50, 255),      # Magenta
                'bottle': (50, 255, 255),   # Cyan
                'chair': (255, 255, 50),    # Yellow
            },
            'default_color': (255, 128, 0),  # Orange
            'show_score': True,
        }
        
        # Merge provided style with defaults
        if style:
            default_style.update(style)
        style = default_style

        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        draw = ImageDraw.Draw(img)
        
        for det in detections:
            # Get box coordinates
            x1, y1, x2, y2 = [int(x) for x in det['bbox']]
            label = det['label']
            
            # Pick color for this class
            color = style['colors'].get(label.lower(), style['default_color'])
            
            # Draw box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=style['box_width'])
            
            # Prepare label text
            if style['show_score']:
                text = f"{label} {det['score']:.2f}"
            else:
                text = label
            
            # Calculate text size and position
            text_x = x1 + style['text_offset'][0]
            text_y = y1 - style['text_offset'][1] - style['text_size']
            
            # Draw text background if enabled
            if style['text_background']:
                # Get text size and add padding
                text_w = len(text) * style['text_size'] * 0.7  # Approximate width
                text_h = style['text_size'] * 1.2
                pad = 2
                draw.rectangle(
                    [text_x - pad, text_y - pad, 
                     text_x + text_w + pad, text_y + text_h + pad],
                    fill=(255, 255, 255),
                    outline=color
                )
            
            # Draw label
            draw.text((text_x, text_y), text, fill=color)
        
        return img


def load_image_file(path: str):
    with open(path, 'rb') as f:
        return f.read()


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print('Usage: python detector.py <image-path>')
        sys.exit(1)

    det = Detector(pretrained=False)
    imgb = load_image_file(sys.argv[1])
    preds = det.predict_bytes(imgb)
    print('Detections:', preds)
