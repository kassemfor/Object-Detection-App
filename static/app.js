const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const origImg = document.getElementById('origImg');
const annotatedImg = document.getElementById('annotatedImg');
const jsonOut = document.getElementById('jsonOut');

const startCam = document.getElementById('startCam');
const stopCam = document.getElementById('stopCam');
const video = document.getElementById('video');
const intervalInput = document.getElementById('interval');
const loadModelBtn = document.getElementById('loadModelBtn');
const modelStatus = document.getElementById('modelStatus');
const currentModel = document.getElementById('currentModel');
const loadModelBtnLive = document.getElementById('loadModelBtnLive');
const modelStatusLive = document.getElementById('modelStatusLive');
const currentModelLive = document.getElementById('currentModelLive');

let stream = null;
let captureInterval = null;

uploadBtn.addEventListener('click', async () => {
  const f = fileInput.files[0];
  if (!f) return alert('Please pick an image file');

  const reader = new FileReader();
  reader.onload = async (e) => {
    origImg.src = e.target.result;

    // send to server as multipart along with threshold only (model switch happens via Set Model action)
    const form = new FormData();
    form.append('image', f);
    const threshold = document.getElementById('threshold').value;
    form.append('threshold', threshold);

    const res = await fetch('/detect', { method: 'POST', body: form });
    const data = await res.json();
    showResult(data);
  };
  reader.readAsDataURL(f);
});

function showResult(data) {
  if (data.annotated_image) {
    annotatedImg.src = 'data:image/jpeg;base64,' + data.annotated_image;
  }
  jsonOut.textContent = JSON.stringify(data.detections, null, 2);
}

async function startCamera() {
  if (stream) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    startCam.disabled = true;
    stopCam.disabled = false;

    // start periodic capture
    const ms = parseInt(intervalInput.value || '500', 10);
    captureInterval = setInterval(captureFrameAndDetect, Math.max(100, ms));
  } catch (err) {
    alert('Could not access camera: ' + err.message);
  }
}

function stopCamera() {
  if (!stream) return;
  clearInterval(captureInterval);
  captureInterval = null;
  const tracks = stream.getTracks();
  tracks.forEach(t => t.stop());
  video.srcObject = null;
  stream = null;
  startCam.disabled = false;
  stopCam.disabled = true;
}

async function captureFrameAndDetect() {
  if (!stream) return;
  // draw video frame to canvas
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  // convert to blob and send as raw body
  canvas.toBlob(async (blob) => {
    try {
      // create a FormData so we can include model/threshold
      const form = new FormData();
      const file = new File([blob], 'frame.jpg', { type: 'image/jpeg' });
      form.append('image', file);
      const model = document.getElementById('modelSelectLive').value;
      const threshold = document.getElementById('thresholdLive').value;
      form.append('model', model);
      form.append('threshold', threshold);

      const res = await fetch('/detect', { method: 'POST', body: form });
      const data = await res.json();

      // show original from canvas
      origImg.src = canvas.toDataURL('image/png');
      showResult(data);
    } catch (err) {
      console.error('detect error', err);
    }
  }, 'image/jpeg');
}

startCam.addEventListener('click', startCamera);
stopCam.addEventListener('click', stopCamera);

// Model load actions
async function loadModel(name) {
  try {
    // POST to /set_model, start background loading
    const res = await fetch('/set_model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: name })
    });
    if (!res.ok && res.status !== 202) {
      const j = await res.json();
      showToast('Error: ' + (j.error || 'failed to request model load'), 'error');
      return;
    }

    // start polling status and disable load buttons while loading
    loadModelBtn.disabled = true;
    loadModelBtnLive.disabled = true;
    
    // Initial UI update to show loading state
    updateModelUI({ loading: true, current: name });

    const poll = setInterval(async () => {
      try {
        const s = await fetch('/model');
        const j = await s.json();
        updateModelUI(j);

        if (!j.loading) {
          clearInterval(poll);
          loadModelBtn.disabled = false;
          loadModelBtnLive.disabled = false;
        }
      } catch (err) {
        console.error('model status poll error', err);
        showToast('Error checking model status: ' + err.message, 'error');
      }
    }, 800);
  } catch (err) {
    showToast('Failed to request model load: ' + err.message, 'error');
  }
}

loadModelBtn?.addEventListener('click', () => {
  const name = document.getElementById('modelSelect').value;
  loadModel(name);
});

loadModelBtnLive?.addEventListener('click', () => {
  const name = document.getElementById('modelSelectLive').value;
  loadModel(name);
});

// Toast notification helper
function showToast(message, type = '') {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = message;
  toast.className = 'toast visible ' + type;
  setTimeout(() => {
    toast.className = 'toast';
  }, 3000);
}

// Update model status and indicators in UI
function updateModelUI(status) {
  const statusDiv = document.getElementById('modelStatus');
  const statusDivLive = document.getElementById('modelStatusLive');
  const sel = document.getElementById('modelSelect');
  const selLive = document.getElementById('modelSelectLive');

  // Update status text
  currentModel.textContent = status.current || 'none';
  currentModelLive.textContent = status.current || 'none';

  // Update status indicator classes
  [statusDiv, statusDivLive].forEach(div => {
    if (!div) return;
    div.className = 'status-indicator';
    if (status.loading) {
      div.classList.add('loading');
    } else if (status.error) {
      div.classList.add('error');
    }
  });

  // Add model to dropdowns if needed and select it
  if (status.current) {
    [sel, selLive].forEach((sEl) => {
      if (!sEl) return;
      const exists = Array.from(sEl.options).some(o => o.value === status.current);
      if (!exists) {
        const opt = document.createElement('option');
        opt.value = status.current;
        opt.textContent = status.current + ' (server)';
        sEl.appendChild(opt);
      }
      sEl.value = status.current;
    });
  }

  // Show error toast if any
  if (status.error) {
    showToast('Model load failed: ' + status.error, 'error');
  }
}

// Fetch model status and update UI
async function refreshModelStatus() {
  try {
    const res = await fetch('/model');
    if (!res.ok) return;
    const j = await res.json();
    updateModelUI(j);
  } catch (err) {
    console.error('refreshModelStatus error', err);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  refreshModelStatus();
});

// allow changing interval
intervalInput.addEventListener('change', () => {
  if (captureInterval) {
    clearInterval(captureInterval);
    const ms = parseInt(intervalInput.value || '500', 10);
    captureInterval = setInterval(captureFrameAndDetect, Math.max(100, ms));
  }
});
