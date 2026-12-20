const clock = document.getElementById("clock");
const date = document.getElementById("date");
const cameraForm = document.getElementById("camera-form");
const cameraUrl = document.getElementById("camera-url");
const cameraFeed = document.getElementById("camera-feed");
const phoneCamera = document.getElementById("phone-camera");
const startPhoneCamera = document.getElementById("start-phone-camera");
const stopPhoneCamera = document.getElementById("stop-phone-camera");
const cameraPlaceholder = document.getElementById("camera-placeholder");
const cameraMessage = document.getElementById("camera-message");
const cameraStatus = document.getElementById("camera-status");
const cameraPill = document.getElementById("camera-pill");
const systemStatus = document.getElementById("system-status");

let connectionTimeout = null;
let phoneStream = null;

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

function stopPhoneFeed() {
  if (phoneStream) phoneStream.getTracks().forEach(track => track.stop());
  phoneStream = null;
  phoneCamera.srcObject = null;
  phoneCamera.hidden = true;
  stopPhoneCamera.disabled = true;
}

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
    cameraMessage.textContent = "Phone camera is running. AI pothole detection is not connected yet.";
    systemStatus.textContent = "PHONE CAMERA · AI STANDBY";
    startPhoneCamera.disabled = true;
    stopPhoneCamera.disabled = false;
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
    cameraMessage.textContent = "Trying to open the MJPEG stream…";
    systemStatus.textContent = "CAMERA CONNECTING";
    cameraPlaceholder.hidden = false;
    cameraFeed.hidden = true;
    cameraFeed.src = parsed.href;
    cameraFeed.hidden = false;
    cameraPlaceholder.hidden = true;

    connectionTimeout = setTimeout(() => {
      if (!cameraFeed.naturalWidth) {
        cameraFeed.hidden = true;
        cameraPlaceholder.hidden = false;
        setCameraState("Offline", "DISCONNECTED",
          "No image received. Check the /stream URL, camera power and Wi-Fi network.",
          "SYSTEM STANDBY");
      }
    }, 10000);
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
  cameraMessage.textContent = "Camera image received. AI detection is still awaiting the ONNX model.";
  systemStatus.textContent = "ESP32-CAM ONLINE · AI STANDBY";
});

cameraFeed.addEventListener("error", () => {
  cameraFeed.hidden = true;
  cameraPlaceholder.hidden = false;
  setCameraState("Offline", "DISCONNECTED",
    "Couldn't load the stream. Check the camera address and make sure both devices are on the same network.",
    "SYSTEM STANDBY");
});

document.getElementById("clear-records").addEventListener("click", () => {
  document.getElementById("records-body").innerHTML =
    '<tr class="empty-row"><td colspan="4">No detections recorded yet.</td></tr>';
});

// YOLOv8/ONNX inference will be added after the trained model is exported.
// Camera preview works independently of the AI pipeline.
