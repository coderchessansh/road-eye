const clock = document.getElementById("clock");
const date = document.getElementById("date");
const cameraForm = document.getElementById("camera-form");
const cameraUrl = document.getElementById("camera-url");
const cameraFeed = document.getElementById("camera-feed");
const cameraPlaceholder = document.getElementById("camera-placeholder");
const cameraMessage = document.getElementById("camera-message");
const cameraStatus = document.getElementById("camera-status");
const cameraPill = document.getElementById("camera-pill");
const systemStatus = document.getElementById("system-status");

let connectionTimeout = null;

function updateClock() {
  const now = new Date();
  clock.textContent = now.toLocaleTimeString();
  date.textContent = now.toLocaleDateString(undefined, {
    weekday: "short", year: "numeric", month: "short", day: "numeric"
  });
}
updateClock();
setInterval(updateClock, 1000);

function setCameraOffline(message) {
  if (connectionTimeout) clearTimeout(connectionTimeout);
  cameraFeed.removeAttribute("src");
  cameraFeed.hidden = true;
  cameraPlaceholder.hidden = false;
  cameraStatus.textContent = "Offline";
  cameraPill.textContent = "DISCONNECTED";
  cameraPill.className = "pill offline";
  cameraMessage.textContent = message;
  systemStatus.textContent = "SYSTEM STANDBY";
}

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

    if (connectionTimeout) clearTimeout(connectionTimeout);
    cameraFeed.removeAttribute("src");
    cameraStatus.textContent = "Connecting";
    cameraPill.textContent = "CONNECTING";
    cameraPill.className = "pill waiting";
    cameraMessage.textContent = "Trying to open the MJPEG stream…";
    systemStatus.textContent = "CAMERA CONNECTING";
    cameraPlaceholder.hidden = false;
    cameraFeed.hidden = true;

    // The standard AI-Thinker camera web-server sketch exposes its MJPEG feed at /stream.
    cameraFeed.src = parsed.href;
    cameraFeed.hidden = false;
    cameraPlaceholder.hidden = true;

    connectionTimeout = setTimeout(() => {
      if (!cameraFeed.naturalWidth) {
        setCameraOffline("No image received. Check the /stream URL, camera power and Wi-Fi network.");
      }
    }, 10000);
  } catch {
    cameraMessage.textContent = "That URL doesn't look valid. Use an http:// or https:// address.";
  }
});

cameraFeed.addEventListener("load", () => {
  if (connectionTimeout) clearTimeout(connectionTimeout);
  cameraStatus.textContent = "Connected";
  cameraPill.textContent = "STREAM RECEIVED";
  cameraPill.className = "pill";
  cameraPill.style.color = "#8de0aa";
  cameraPill.style.background = "#183b29";
  cameraMessage.textContent = "Camera image received. AI detection is still awaiting the ONNX model.";
  systemStatus.textContent = "CAMERA ONLINE · AI STANDBY";
});

cameraFeed.addEventListener("error", () => {
  setCameraOffline("Couldn't load the stream. Check the camera address and make sure both devices are on the same network.");
});

document.getElementById("clear-records").addEventListener("click", () => {
  document.getElementById("records-body").innerHTML =
    '<tr class="empty-row"><td colspan="4">No detections recorded yet.</td></tr>';
});

// YOLOv8/ONNX inference will be added after the trained model is exported.
// Note: displaying a cross-origin camera stream does not automatically allow
// JavaScript to read its frames for AI processing; that needs a CORS-safe frame path.
