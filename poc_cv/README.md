# Computer Vision Object Detection Demo

A web-based demo that uses PyTorch's pre-trained models (Faster R-CNN and SSD) for real-time object detection, featuring an interactive UI with file upload and live camera support.

## Features

- **Multiple Detection Models**:
  - Faster R-CNN (higher accuracy)
  - SSD MobileNet (faster inference)
  - Runtime model switching without restart
  
- **Interactive Web UI**:
  - File upload with instant detection
  - Live camera feed with continuous detection
  - Visual feedback for model loading and status
  - Customizable detection threshold
  
- **Visualization**:
  - Bounding boxes with custom colors per class
  - Confidence scores
  - Adjustable detection threshold
  - Real-time annotations

## Quick Start

1. Create a virtual environment and install dependencies:

```powershell
python -m venv benv
.\benv\Scripts\activate
python -m pip install -r requirements.txt
```

1. Run the demo:

```powershell
python poc_cv/app.py
```

1. Open a browser and visit:

- `http://127.0.0.1:5000/`

## CI

This repository includes a lightweight GitHub Actions workflow that runs on pushes and pull requests to `main`. It performs quick lint and syntax checks so CI can run fast without installing large ML packages.

Badge (build status):

![CI](https://github.com/kassemfor/Object-Detection-App/actions/workflows/ci.yml/badge.svg)

## Usage

### File Upload Detection

1. Choose a model from the dropdown (SSD for speed, Faster R-CNN for accuracy)
2. Click "Load Model" and wait for loading to complete
3. Adjust the confidence threshold if needed (0.0-1.0)
4. Click "Choose File" to select an image
5. Click "Upload & Detect" to run detection

### Live Camera Detection

1. Select your preferred model and threshold
2. Click "Load Model" to switch models if needed
3. Click "Start Camera" to begin
4. Adjust the detection interval (ms) to control frequency
5. Click "Stop Camera" when done

The app shows both the original and annotated images, along with detected objects and their confidence scores.

## Project Structure

- `detector.py` — PyTorch model wrapper with visualization
- `app.py` — Flask web server and API endpoints
- `test_run.py` — Command-line test script
- `templates/index.html` — Web UI template
- `static/` — JavaScript and CSS assets

## Implementation Details

- Uses torchvision's pre-trained detection models
- Async model loading to prevent UI blocking
- Base64 image encoding for instant preview
- WebRTC for camera capture
- Custom visualization with per-class colors

## Development Notes

- The development server is not production-ready
- Model loading can be slow, especially for Faster R-CNN
- Live detection works best with SSD for real-time performance
- For production, consider:
  - ONNX/TorchScript conversion
  - Worker threads for detection
  - WebSocket for lower latency streaming
  - Production WSGI server

## Requirements

- Python 3.8+
- PyTorch and torchvision
- Flask
- Pillow
- Modern web browser with WebRTC support

## License

MIT License - feel free to use and modify for your projects.
