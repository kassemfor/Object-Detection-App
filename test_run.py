from urllib.parse import urlparse
import requests
import sys
from detector import load_image_file, Detector


def download_image(url: str) -> bytes:
    """Download image bytes from URL."""
    resp = requests.get(url, verify=False)  # Note: only for demo/test purposes
    resp.raise_for_status()
    return resp.content


def get_image(path_or_url: str) -> bytes:
    """Get image bytes from path or URL."""
    if urlparse(path_or_url).scheme in ('http', 'https'):
        return download_image(path_or_url)
    return load_image_file(path_or_url)


EXAMPLE_URLS = [
    'https://farm4.staticflickr.com/3107/2431402435_8462e51509_z.jpg',  # Street view with people, cars
    'https://farm3.staticflickr.com/2570/3768784950_e35ce4866e_z.jpg',  # Dogs playing
    'https://farm4.staticflickr.com/3773/9586943706_b1b3e1e872_z.jpg',  # Cat portrait
]


def local_test(image_path: str):
    det = Detector()
    img_bytes = get_image(image_path)
    preds = det.predict_bytes(img_bytes)
    
    # Print detections
    print('Local detections:')
    for p in preds:
        print(f"- {p['label']}: {p['score']:.2f} @ {[int(x) for x in p['bbox']]}")
    
    # Draw and save visualizations with custom style
    if preds:
        # Example custom style (larger boxes, different colors)
        style = {
            'box_width': 4,
            'text_size': 20,
            'colors': {
                'person': (0, 255, 0),      # Green for people
                'car': (255, 165, 0),       # Orange for vehicles
                'dog': (255, 100, 100),     # Pink for animals
            },
            'text_background': True,
            'default_color': (128, 128, 255) # Light blue for other objects
        }
        vis_img = det.draw_detections(img_bytes, preds, style)
        out_path = 'detections.jpg' if image_path.startswith('http') else f"{image_path.rsplit('.', 1)[0]}_detected.jpg"
        vis_img.save(out_path)
        print(f'\nSaved annotated image to: {out_path}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python test_run.py <image-path>')
        sys.exit(1)
    local_test(sys.argv[1])
