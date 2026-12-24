const clock = document.getElementById("clock");
const date = document.getElementById("date");
const cameraForm = document.getElementById("camera-form");
const cameraUrl = document.getElementById("camera-url");
const cameraFeed = document.getElementById("camera-feed");
const phoneCamera = document.getElementById("phone-camera");
const overlay = document.getElementById("detection-overlay");
const overlayCtx = overlay.getContext("2d");
const startPhoneCamera = document.getElementById("start-phone-camera");
const stopPhoneCamera = document.getElementById("stop-phone-camera");
const cameraPlaceholder = document.getElementById("camera-placeholder");
const cameraMessage = document.getElementById("camera-message");
const cameraStatus = document.getElementById("camera-status");
const cameraPill = document.getElementById("camera-pill");
const systemStatus = document.getElementById("system-status");
const modelStatus = document.getElementById("model-status");
const aiPill = document.getElementById("ai-pill");
const aiResultTitle = document.getElementById("ai-result-title");
const aiResultMessage = document.getElementById("ai-result-message");
const inferenceStatus = document.getElementById("inference-status");
const recordsBody = document.getElementById("records-body");
const potholeCount = document.getElementById("pothole-count");

const MODEL_URL = new URL("best.onnx", document.baseURI).href;
const INPUT_SIZE = 640;
const CONFIDENCE_THRESHOLD = 0.25;
const IOU_THRESHOLD = 0.45;
let connectionTimeout = null;
let phoneStream = null;
let session = null;
let inferenceTimer = null;
let inferenceBusy = false;
let lastLoggedAt = 0;
let totalDetections = 0;

function updateClock() {
  const now = new Date();
  clock.textContent = now.toLocaleTimeString();
  date.textContent = now.toLocaleDateString(undefined, {
    weekday: "short", year: "numeric", month: "short", day: "numeric"
  });
}
updateClock();
setInterval(updateClock, 1000);

function setCameraState(status, pill, message, system) {
  cameraStatus.textContent = status;
  cameraPill.textContent = pill;
  cameraPill.className = "pill " + (status === "Offline" ? "offline" : "waiting");
  cameraMessage.textContent = message;
  systemStatus.textContent = system;
}

function setAiMessage(title, message, pill, state = "waiting") {
  aiResultTitle.textContent = title;
  aiResultMessage.textContent = message;
  aiPill.textContent = pill;
  aiPill.className = "pill " + state;
}

function clearOverlay() {
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
}

function stopInference() {
  if (inferenceTimer) clearTimeout(inferenceTimer);
  inferenceTimer = null;
  inferenceBusy = false;
  clearOverlay();
  inferenceStatus.textContent = "Stopped";
}

function stopPhoneFeed() {
  stopInference();
  if (phoneStream) phoneStream.getTracks().forEach(track => track.stop());
  phoneStream = null;
  phoneCamera.srcObject = null;
  phoneCamera.hidden = true;
  stopPhoneCamera.disabled = true;
}

function addRecord(confidence) {
  const now = new Date();
  if (recordsBody.querySelector(".empty-row")) recordsBody.innerHTML = "";
  const row = document.createElement("tr");
  const timeCell = document.createElement("td");
  const resultCell = document.createElement("td");
  const confidenceCell = document.createElement("td");
  const statusCell = document.createElement("td");
  timeCell.textContent = now.toLocaleTimeString();
  resultCell.textContent = "Pothole";
  confidenceCell.textContent = (confidence * 100).toFixed(1) + "%";
  statusCell.textContent = "Detected";
  row.append(timeCell, resultCell, confidenceCell, statusCell);
  recordsBody.prepend(row);
  totalDetections += 1;
  potholeCount.textContent = String(totalDetections);
}

function letterbox(video) {
  const sourceWidth = video.videoWidth;
  const sourceHeight = video.videoHeight;
  const scale = Math.min(INPUT_SIZE / sourceWidth, INPUT_SIZE / sourceHeight);
  const resizedWidth = Math.round(sourceWidth * scale);
  const resizedHeight = Math.round(sourceHeight * scale);
  const padX = (INPUT_SIZE - resizedWidth) / 2;
  const padY = (INPUT_SIZE - resizedHeight) / 2;

  const canvas = document.createElement("canvas");
  canvas.width = INPUT_SIZE;
  canvas.height = INPUT_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.drawImage(video, padX, padY, resizedWidth, resizedHeight);

  const pixels = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const planeSize = INPUT_SIZE * INPUT_SIZE;
  const input = new Float32Array(3 * planeSize);
  for (let i = 0; i < planeSize; i++) {
    input[i] = pixels[i * 4] / 255;
    input[planeSize + i] = pixels[i * 4 + 1] / 255;
    input[2 * planeSize + i] = pixels[i * 4 + 2] / 255;
  }
  return {
    tensor: new ort.Tensor("float32", input, [1, 3, INPUT_SIZE, INPUT_SIZE]),
    scale, padX, padY, sourceWidth, sourceHeight
  };
}

function intersectionOverUnion(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return intersection / (areaA + areaB - intersection + 1e-6);
}

function decodeOutput(output, transform) {
  const dims = output.dims;
  const data = output.data;
  let features, anchors, channelsFirst;
  if (dims.length !== 3) throw new Error("Unexpected model output shape: " + dims.join("×"));
  channelsFirst = dims[1] < dims[2];
  features = channelsFirst ? dims[1] : dims[2];
  anchors = channelsFirst ? dims[2] : dims[1];
  if (features < 5) throw new Error("Model output does not contain a pothole class score.");

  const valueAt = (anchor, feature) =>
    channelsFirst ? data[feature * anchors + anchor] : data[anchor * features + feature];

  const boxes = [];
  for (let i = 0; i < anchors; i++) {
    const score = valueAt(i, 4);
    if (score < CONFIDENCE_THRESHOLD) continue;

    const cx = valueAt(i, 0);
    const cy = valueAt(i, 1);
    const width = valueAt(i, 2);
    const height = valueAt(i, 3);

    const x1 = Math.max(0, (cx - width / 2 - transform.padX) / transform.scale);
    const y1 = Math.max(0, (cy - height / 2 - transform.padY) / transform.scale);
    const x2 = Math.min(transform.sourceWidth, (cx + width / 2 - transform.padX) / transform.scale);
    const y2 = Math.min(transform.sourceHeight, (cy + height / 2 - transform.padY) / transform.scale);
    if (x2 > x1 && y2 > y1) boxes.push({ x1, y1, x2, y2, score });
  }

  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of boxes) {
    if (kept.every(existing => intersectionOverUnion(box, existing) <= IOU_THRESHOLD)) {
      kept.push(box);
    }
  }
  return kept;
}

function drawDetections(boxes, width, height) {
  overlay.width = width;
  overlay.height = height;
  overlayCtx.clearRect(0, 0, width, height);
  overlayCtx.lineWidth = Math.max(2, width / 320);
  overlayCtx.font = "bold " + Math.max(13, width / 35) + "px system-ui";
  for (const box of boxes) {
    const w = box.x2 - box.x1;
    const h = box.y2 - box.y1;
    overlayCtx.strokeStyle = "#ff7a24";
    overlayCtx.fillStyle = "#ff7a24";
    overlayCtx.strokeRect(box.x1, box.y1, w, h);
    const label = "Pothole " + (box.score * 100).toFixed(0) + "%";
    const labelWidth = overlayCtx.measureText(label).width + 12;
    const labelY = Math.max(0, box.y1 - 25);
    overlayCtx.fillRect(box.x1, labelY, labelWidth, 24);
    overlayCtx.fillStyle = "#111114";
    overlayCtx.fillText(label, box.x1 + 6, labelY + 17);
  }
}

async function runInference() {
  if (!session || !phoneStream || phoneCamera.readyState < 2 || inferenceBusy) return;
  inferenceBusy = true;
  try {
    const prepared = letterbox(phoneCamera);
    const feeds = { [session.inputNames[0]]: prepared.tensor };
    const outputMap = await session.run(feeds);
    const output = outputMap[session.outputNames[0]];
    const boxes = decodeOutput(output, prepared);
    drawDetections(boxes, prepared.sourceWidth, prepared.sourceHeight);

    if (boxes.length) {
      const best = boxes[0];
      setAiMessage("Pothole detected", boxes.length + " possible pothole(s) in the current frame. Best confidence: " +
        (best.score * 100).toFixed(1) + "%.", "POTHOLE FOUND", "offline");
      inferenceStatus.textContent = "Running · " + boxes.length + " box(es)";
      const now = Date.now();
      if (now - lastLoggedAt > 8000) {
        addRecord(best.score);
        lastLoggedAt = now;
      }
    } else {
      setAiMessage("No pothole detected", "No potholes found in the latest analysed frame.", "SCANNING", "waiting");
      inferenceStatus.textContent = "Running · no detection";
    }
  } catch (error) {
    console.error(error);
    setAiMessage("Detection error", error.message || "Could not process this camera frame.", "ERROR", "offline");
    inferenceStatus.textContent = "Error";
    stopInference();
  } finally {
    inferenceBusy = false;
    if (phoneStream) inferenceTimer = setTimeout(runInference, 900);
  }
}

function startInference() {
  if (!session || !phoneStream || inferenceTimer) return;
  setAiMessage("Scanning camera…", "Road Eye is analysing frames from the phone camera.", "SCANNING");
  inferenceStatus.textContent = "Running";
  runInference();
}

async function loadModel() {
  try {
    if (!window.ort) throw new Error("ONNX Runtime could not be loaded. Check your internet connection.");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";
    setAiMessage("Loading Road Eye model…", "Downloading best.onnx from this GitHub Pages site.", "LOADING MODEL");
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    modelStatus.textContent = "Ready";
    aiPill.textContent = "MODEL READY";
    aiPill.className = "pill";
    aiPill.style.color = "#8de0aa";
    aiPill.style.background = "#183b29";
    setAiMessage("Road Eye is ready", "Start the phone camera to begin pothole detection.", "READY");
    systemStatus.textContent = "AI MODEL READY";
    if (phoneStream) startInference();
  } catch (error) {
    console.error(error);
    modelStatus.textContent = "Load failed";
    setAiMessage("Model couldn't load", error.message || "Check that best.onnx is in the repository root.", "MODEL ERROR", "offline");
  }
}
loadModel();

startPhoneCamera.addEventListener("click", async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    cameraMessage.textContent = "Camera access isn't available here. Open the GitHub Pages site over HTTPS in a supported browser.";
    return;
  }

  try {
    if (connectionTimeout) clearTimeout(connectionTimeout);
    cameraFeed.removeAttribute("src");
    cameraFeed.hidden = true;
    stopPhoneFeed();

    cameraMessage.textContent = "Waiting for camera permission…";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false
    });

    phoneStream = stream;
    phoneCamera.srcObject = stream;
    phoneCamera.hidden = false;
    cameraPlaceholder.hidden = true;
    await phoneCamera.play();

    cameraStatus.textContent = "Phone camera";
    cameraPill.textContent = "PHONE TEST";
    cameraPill.className = "pill";
    cameraPill.style.color = "#8de0aa";
    cameraPill.style.background = "#183b29";
    cameraMessage.textContent = "Phone camera is running. Road Eye will analyse it when the model is ready.";
    systemStatus.textContent = "PHONE CAMERA · AI ACTIVE";
    startPhoneCamera.disabled = true;
    stopPhoneCamera.disabled = false;
    if (session) startInference();
  } catch (error) {
    stopPhoneFeed();
    cameraPlaceholder.hidden = false;
    setCameraState("Offline", "CAMERA BLOCKED",
      error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access in your browser settings and try again."
        : "Couldn't start the camera. Check browser permission and make sure no other app is using it.",
      "SYSTEM STANDBY");
  }
});

stopPhoneCamera.addEventListener("click", () => {
  stopPhoneFeed();
  cameraPlaceholder.hidden = false;
  startPhoneCamera.disabled = false;
  setCameraState("Offline", "DISCONNECTED", "Phone camera stopped.", "SYSTEM STANDBY");
  setAiMessage("Road Eye is ready", "Start the phone camera to begin pothole detection.", "READY");
});

cameraForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const url = cameraUrl.value.trim();
  if (!url) {
    cameraMessage.textContent = "Enter the ESP32-CAM stream URL first.";
    return;
  }
  try {
    const parsed = new URL(url);
    if (!["http:", "https:"].includes(parsed.protocol)) throw new Error("Invalid protocol");
    stopPhoneFeed();
    startPhoneCamera.disabled = false;
    if (connectionTimeout) clearTimeout(connectionTimeout);
    cameraFeed.removeAttribute("src");
    cameraStatus.textContent = "Connecting";
    cameraPill.textContent = "CONNECTING";
    cameraPill.className = "pill waiting";
    cameraMessage.textContent = "Trying to open the MJPEG stream… AI frame access will need a compatible camera endpoint.";
    systemStatus.textContent = "CAMERA CONNECTING";
    cameraPlaceholder.hidden = false;
    cameraFeed.hidden = true;
    cameraFeed.src = parsed.href;
    cameraFeed.hidden = false;
    cameraPlaceholder.hidden = true;
  } catch {
    cameraMessage.textContent = "That URL doesn't look valid. Use an http:// or https:// address.";
  }
});

cameraFeed.addEventListener("load", () => {
  if (connectionTimeout) clearTimeout(connectionTimeout);
  cameraStatus.textContent = "ESP32-CAM";
  cameraPill.textContent = "STREAM RECEIVED";
  cameraPill.className = "pill";
  cameraPill.style.color = "#8de0aa";
  cameraPill.style.background = "#183b29";
  cameraMessage.textContent = "Camera image received. Browser AI currently runs in phone-camera test mode.";
  systemStatus.textContent = "ESP32-CAM ONLINE · AI READY";
});

cameraFeed.addEventListener("error", () => {
  cameraFeed.hidden = true;
  cameraPlaceholder.hidden = false;
  setCameraState("Offline", "DISCONNECTED",
    "Couldn't load the stream. Check the camera address and make sure both devices are on the same network.",
    "SYSTEM STANDBY");
});

document.getElementById("clear-records").addEventListener("click", () => {
  recordsBody.innerHTML = '<tr class="empty-row"><td colspan="4">No detections recorded yet.</td></tr>';
  totalDetections = 0;
  potholeCount.textContent = "0";
  lastLoggedAt = 0;
});
