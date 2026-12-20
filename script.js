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

function updateClock() {
  const now = new Date();
  clock.textContent = now.toLocaleTimeString();
  date.textContent = now.toLocaleDateString(undefined, {
    weekday: "short", year: "numeric", month: "short", day: "numeric"
  });
}
updateClock();
setInterval(updateClock, 1000);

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

    cameraMessage.textContent = "Trying to load the camera stream…";
    cameraFeed.hidden = false;
    cameraPlaceholder.hidden = true;
    cameraFeed.src = parsed.href;
    cameraStatus.textContent = "Connecting";
    cameraPill.textContent = "CONNECTING";
    cameraPill.className = "pill waiting";
    systemStatus.textContent = "CAMERA CONNECTING";
  } catch {
    cameraMessage.textContent = "That URL doesn't look valid. Use an http:// or https:// address.";
  }
});

cameraFeed.addEventListener("load", () => {
  cameraStatus.textContent = "Connected";
  cameraPill.textContent = "CONNECTED";
  cameraPill.className = "pill";
  cameraPill.style.color = "#8de0aa";
  cameraPill.style.background = "#183b29";
  cameraMessage.textContent = "The stream image loaded. AI detection is not connected yet.";
  systemStatus.textContent = "CAMERA ONLINE · AI STANDBY";
});

cameraFeed.addEventListener("error", () => {
  cameraFeed.hidden = true;
  cameraPlaceholder.hidden = false;
  cameraStatus.textContent = "Offline";
  cameraPill.textContent = "DISCONNECTED";
  cameraPill.className = "pill offline";
  cameraMessage.textContent = "Couldn't load the stream. Check the camera address and network access.";
  systemStatus.textContent = "SYSTEM STANDBY";
});

document.getElementById("clear-records").addEventListener("click", () => {
  document.getElementById("records-body").innerHTML =
    '<tr class="empty-row"><td colspan="4">No detections recorded yet.</td></tr>';
});

// The real YOLOv8/ONNX inference pipeline will be added after model export.
