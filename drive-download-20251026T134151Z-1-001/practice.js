import { HandLandmarker, FilesetResolver } from "./tasks-vision/vision_bundle.mjs";

let running = false;
let session = null;
let webcam = null;
let overlay = null;
let ctx = null;
let handLandmarker = null;
let predictLoopId = null;

// MediaPipe hand connections (skeleton lines)
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],       // Thumb
  [0,5],[5,6],[6,7],[7,8],       // Index
  [5,9],[9,10],[10,11],[11,12],  // Middle
  [9,13],[13,14],[14,15],[15,16],// Ring
  [13,17],[17,18],[18,19],[19,20],// Pinky
  [0,17]                         // Palm base
];

// Prediction smoothing
const SMOOTHING_WINDOW = 5;
let predictionHistory = [];

// --- Softmax helper ---
function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

// Initialize ONNX session
async function initModel() {
  if (!session) {
    session = await ort.InferenceSession.create("./static_hand_signs.onnx");
    console.log("ONNX model loaded");
  }
}

// Initialize MediaPipe HandLandmarker
async function initHandLandmarker() {
  if (!handLandmarker) {
    const vision = await FilesetResolver.forVisionTasks("./tasks-vision");
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "./model/hand_landmarker.task" },
      runningMode: "VIDEO",
      numHands: 1
    });
    console.log("HandLandmarker loaded");
  }
}

// Toggle recognition
async function toggleRecognition() {
  const btn = document.getElementById("start-btn");

  if (!running) {
    await initModel();
    await initHandLandmarker();

    webcam = document.getElementById("webcam");
    overlay = document.getElementById("overlay");
    ctx = overlay.getContext("2d");

    // Start webcam
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    webcam.srcObject = stream;
    await new Promise((resolve) => (webcam.onloadedmetadata = resolve));

    webcam.style.display = "block";
    overlay.style.display = "block";
    btn.textContent = "Stop Recognition";
    running = true;

    predictLoop();
  } else {
    // Stop
    running = false;
    btn.textContent = "Start Recognition";
    if (webcam && webcam.srcObject) {
      webcam.srcObject.getTracks().forEach((track) => track.stop());
      webcam.style.display = "none";
      overlay.style.display = "none";
    }
    if (predictLoopId) {
      cancelAnimationFrame(predictLoopId);
      predictLoopId = null;
    }
    document.getElementById("prediction").textContent = "";
    predictionHistory = [];
  }
}

// Prediction loop
async function predictLoop() {
  if (!running) return;

  const results = handLandmarker.detectForVideo(webcam, performance.now());
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  if (results.landmarks && results.landmarks.length > 0) {
    const landmarks = results.landmarks[0];

    // Flatten x,y,z (pad z if missing)
    let inputData = [];
    for (let pt of landmarks) {
      inputData.push(pt.x, pt.y, pt.z ?? 0);
    }

    let bestLetter = null;
    let bestScore = 0;

    if (inputData.length === 63) {
      const tensor = new ort.Tensor("float32", Float32Array.from(inputData), [1, 63]);
      try {
        const output = await session.run({ input: tensor });
        let prediction = Object.values(output)[0].data;

        // Normalize with softmax
        prediction = softmax(Array.from(prediction));

        // Sort to get top 2
        const sorted = [...prediction].sort((a,b) => b - a);
        const top1 = sorted[0];
        const top2 = sorted[1];

        const maxIndex = prediction.indexOf(top1);
        const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

        // Apply threshold + top-2 gap rule
        if (top1 < 0.7 || (top1 - top2) < 0.15) {
          document.getElementById("prediction").textContent = "No valid sign detected";
          bestScore = top1;
        } else {
          predictionHistory.push({ letter: letters[maxIndex], confidence: top1 });
          if (predictionHistory.length > SMOOTHING_WINDOW) {
            predictionHistory.shift();
          }

          // Compute smoothed result
          const avg = {};
          predictionHistory.forEach(p => {
            if (!avg[p.letter]) avg[p.letter] = [];
            avg[p.letter].push(p.confidence);
          });

          for (let [letter, scores] of Object.entries(avg)) {
            const mean = scores.reduce((a,b) => a+b, 0) / scores.length;
            if (mean > bestScore) {
              bestScore = mean;
              bestLetter = letter;
            }
          }

          document.getElementById("prediction").textContent =
            `Prediction: ${bestLetter} (${(bestScore*100).toFixed(2)}%)`;
        }

      } catch (err) {
        console.error("ONNX run error:", err);
      }
    }

    // Pick color based on confidence
    let color = "red";
    if (bestScore >= 0.8) color = "lime";
    else if (bestScore >= 0.5) color = "orange";
    else color = "red";

    // Draw skeleton lines
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    for (let [start, end] of HAND_CONNECTIONS) {
      const s = landmarks[start];
      const e = landmarks[end];
      ctx.beginPath();
      ctx.moveTo(s.x * overlay.width, s.y * overlay.height);
      ctx.lineTo(e.x * overlay.width, e.y * overlay.height);
      ctx.stroke();
    }

    // Draw landmarks (joints)
    ctx.fillStyle = color;
    for (let pt of landmarks) {
      ctx.beginPath();
      ctx.arc(pt.x * overlay.width, pt.y * overlay.height, 4, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  predictLoopId = requestAnimationFrame(predictLoop);
}

// Button listener
document.getElementById("start-btn").addEventListener("click", toggleRecognition);
