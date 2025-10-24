import io
import base64
from threading import Thread, Lock
from flask import Flask, request, jsonify, render_template
from detector import Detector

# Serve templates/static from the poc_cv package folder
app = Flask(__name__, static_folder='static', template_folder='templates')
detector = Detector()

# Model loading state
model_state_lock = Lock()
model_state = {
    'loading': False,
    'current': detector.model_name,
    'error': None,
}

def _set_model_background(name, pretrained=None):
    """Load model in background thread and update model_state."""
    with model_state_lock:
        model_state['loading'] = True
        model_state['error'] = None

    try:
        detector.set_model(name, pretrained=pretrained)
        with model_state_lock:
            model_state['current'] = detector.model_name
    except Exception as e:
        with model_state_lock:
            model_state['error'] = str(e)
    finally:
        with model_state_lock:
            model_state['loading'] = False


@app.route('/')
def index():
    """Landing page - upload image or switch to live camera detection."""
    return render_template('index.html')


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


def _image_to_base64(img):
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    b = buf.getvalue()
    return base64.b64encode(b).decode('ascii')


@app.route('/detect', methods=['POST'])
def detect():
    """Accepts multipart/form-data with file under 'image' or raw bytes (camera frames).

    Returns JSON with detections and a base64-encoded annotated image under 'annotated_image'.
    """
    # Accepts multipart/form-data with file under 'image' or raw bytes
    if 'image' in request.files:
        f = request.files['image']
        image_bytes = f.read()
    else:
        # raw body bytes (camera capture sending blob)
        image_bytes = request.get_data()

    # Optional threshold parameter comes from form fields (do not change model synchronously here)
    threshold = None
    if request.form:
        thr = request.form.get('threshold')
        try:
            if thr is not None:
                threshold = float(thr)
        except ValueError:
            threshold = None

    if threshold is not None:
        detector.threshold = threshold

    # Run prediction with the currently loaded model
    preds = detector.predict_bytes(image_bytes)

    # Draw annotated image and return as base64 so the webpage can show it immediately
    try:
        vis = detector.draw_detections(image_bytes, preds)
        b64 = _image_to_base64(vis)
    except Exception:
        b64 = None

    return jsonify({'detections': preds, 'annotated_image': b64})


@app.route('/set_model', methods=['POST'])
def set_model():
    """Request the server to load/switch to a different model in the background.

    Expects JSON or form data with 'model' (model name) and optional 'pretrained' (true/false).
    Returns 202 Accepted while loading, or 200 if already current.
    """
    name = None
    pretrained = None
    if request.is_json:
        j = request.get_json()
        name = j.get('model')
        pretrained = j.get('pretrained')
    else:
        name = request.form.get('model')
        p = request.form.get('pretrained')
        if p is not None:
            pretrained = p.lower() in ('1', 'true', 'yes')

    if not name:
        return jsonify({'error': 'model parameter required'}), 400

    with model_state_lock:
        if model_state['loading']:
            return jsonify({'status': 'loading', 'current': model_state['current']}), 202
        if model_state['current'] == name:
            return jsonify({'status': 'ok', 'current': model_state['current']}), 200

        # start background loader
        t = Thread(target=_set_model_background, args=(name, pretrained), daemon=True)
        t.start()
        return jsonify({'status': 'loading', 'current': model_state['current']}), 202


@app.route('/model', methods=['GET'])
def model_status():
    with model_state_lock:
        return jsonify(model_state)


if __name__ == '__main__':
    # Bind to all interfaces so remote devices on the same LAN can access the camera UI if needed
    app.run(host='0.0.0.0', port=5000)
