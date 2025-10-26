import { HandLandmarker, FilesetResolver } from "./tasks-vision/vision_bundle.mjs";

let session = null;
let labels = [];
let handLandmarker = null;
let webcam = null;
let recognitionActive = false;
let predictLoopId = null;
let bestPrediction = { letter: null, confidence: 0 };

// MediaPipe hand connections (skeleton)
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],       // Thumb
  [0,5],[5,6],[6,7],[7,8],       // Index
  [5,9],[9,10],[10,11],[11,12],  // Middle
  [9,13],[13,14],[14,15],[15,16],// Ring
  [13,17],[17,18],[18,19],[19,20],// Pinky
  [0,17]                         // Palm base
];

let overlay = null;
let ctx = null;


// --- Softmax ---
function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

// --- Load ONNX + CSV ---
async function loadModel() {
  if (!session) {
    session = await ort.InferenceSession.create("static_hand_signs.onnx");
    console.log("ONNX model loaded");
  }

  if (!labels.length) {
    const resp = await fetch("sorted_static_hand_signs.csv");
    const text = await resp.text();
    const lines = text.trim().split("\n").slice(1); // skip header
    const rawLabels = lines.map(line => line.split(",")[0]);
    labels = [...new Set(rawLabels.filter(l => /^[A-E]$/))];
    console.log("Labels loaded:", labels);
  }
}

// --- Init MediaPipe HandLandmarker ---
async function initHandLandmarker() {
  if (!handLandmarker) {
    const vision = await FilesetResolver.forVisionTasks("./tasks-vision");
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "./model/hand_landmarker.task" },
      runningMode: "VIDEO",
      numHands: 1
    });
    console.log("HandLandmarker initialized");
  }
}

// --- Start recognition ---
async function startRecognition() {
  if (recognitionActive) return;

  await loadModel();
  await initHandLandmarker();

  webcam = document.getElementById("webcam");
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  webcam.srcObject = stream;
  await new Promise(resolve => (webcam.onloadedmetadata = resolve));

  overlay = document.getElementById("overlay");
  ctx = overlay.getContext("2d");

  recognitionActive = true;
  bestPrediction = { letter: null, confidence: 0 };
  document.getElementById("recognizedLetter").textContent = "Recognized Letter: ...";
  document.getElementById("retryRecognition").style.display = "none";

  predictLoop();
}

// --- Stop recognition ---
function stopRecognition() {
  recognitionActive = false;

  if (webcam && webcam.srcObject) {
    webcam.srcObject.getTracks().forEach(track => track.stop());
    webcam.srcObject = null;
  }

  if (predictLoopId) {
    cancelAnimationFrame(predictLoopId);
    predictLoopId = null;
  }

  // ✅ Clear skeleton when webcam turns off
  if (ctx && overlay) {
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }
}


// --- Retry recognition ---
function retryRecognition() {
  bestPrediction = { letter: null, confidence: 0 };
  document.getElementById("recognizedLetter").textContent = "Recognized Letter: ...";
  document.getElementById("retryRecognition").style.display = "none";

  // Restart recognition
  if (!recognitionActive) {
    recognitionActive = true;
    predictLoop();
  }
}

// --- Prediction loop ---
async function predictLoop() {
  if (!recognitionActive) return;

  const results = handLandmarker.detectForVideo(webcam, performance.now());

  // Clear overlay every frame
  if (ctx && overlay) {
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  if (results.landmarks && results.landmarks.length > 0) {
    const lm = results.landmarks[0];
    const inputData = [];
    lm.forEach(pt => inputData.push(pt.x, pt.y, pt.z ?? 0));

    if (inputData.length === 63) {
      try {
        const tensor = new ort.Tensor("float32", Float32Array.from(inputData), [1, 63]);
        const output = await session.run({ input: tensor });  // ✅ fixed
        let scores = Object.values(output)[0].data;
        scores = softmax(Array.from(scores));

        const maxIndex = scores.indexOf(Math.max(...scores));
        const confidence = scores[maxIndex];
        const recognized = labels[maxIndex] || "None";

        // Only update prediction if not frozen
        if (!bestPrediction.frozen && confidence > bestPrediction.confidence) {
          bestPrediction = { letter: recognized, confidence, frozen: false };
        }

        // Freeze the letter output at ≥90%
        if (!bestPrediction.frozen && bestPrediction.confidence >= 0.9) {
          bestPrediction.frozen = true;
          document.getElementById("recognizedLetter").textContent =
            `Recognized Letter: ${bestPrediction.letter} (${(bestPrediction.confidence * 100).toFixed(1)}%)`;
          document.getElementById("retryRecognition").style.display = "inline-block";
        }

        // Pick skeleton color based on confidence
        let color = "red";
        if (confidence >= 0.8) color = "lime";
        else if (confidence >= 0.5) color = "orange";

        // Draw skeleton lines
        if (ctx && overlay) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          for (let [start, end] of HAND_CONNECTIONS) {
            const s = lm[start];
            const e = lm[end];
            ctx.beginPath();
            ctx.moveTo(s.x * overlay.width, s.y * overlay.height);
            ctx.lineTo(e.x * overlay.width, e.y * overlay.height);
            ctx.stroke();
          }

          // Draw joints
          ctx.fillStyle = color;
          for (let pt of lm) {
            ctx.beginPath();
            ctx.arc(pt.x * overlay.width, pt.y * overlay.height, 4, 0, 2 * Math.PI);
            ctx.fill();
          }
        }
      } catch (err) {
        console.error("ONNX run error:", err);
      }
    }
  }

  // Continue loop regardless of freeze → skeleton always updates
  predictLoopId = requestAnimationFrame(predictLoop);
}



// --- Return best answer ---
function getAutoDetectedAnswer() {
  return bestPrediction.confidence >= 0.9 ? bestPrediction.letter : null;
}

// --- Expose globally ---
window.startRecognition = startRecognition;
window.stopRecognition = stopRecognition;
window.retryRecognition = retryRecognition;
window.getAutoDetectedAnswer = getAutoDetectedAnswer;
