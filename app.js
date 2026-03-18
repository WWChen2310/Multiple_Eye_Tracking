import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ═══════════════════════════════════════════════════════════════════════════════
//  DOM
// ═══════════════════════════════════════════════════════════════════════════════
const video        = document.getElementById("webcam");
const canvas       = document.getElementById("overlay");
const ctx          = canvas.getContext("2d");
const statusEl     = document.getElementById("status");
const faceCountEl  = document.getElementById("face-count");
const fpsEl        = document.getElementById("fps-counter");
const calibStatusEl= document.getElementById("calib-status");

const btnCalibrate = document.getElementById("btn-calibrate");
const btnResetCal  = document.getElementById("btn-reset-calib");
const calibOverlay = document.getElementById("calib-overlay");
const calibTarget  = document.getElementById("calib-target");
const calibMsg     = document.getElementById("calib-msg");
const calibProgress= document.getElementById("calib-progress");

const headWSlider  = document.getElementById("head-weight-slider");
const headWVal     = document.getElementById("head-weight-value");
const smoothSlider = document.getElementById("smooth-slider");
const smoothVal    = document.getElementById("smooth-value");
const showDebugCb  = document.getElementById("show-debug");

// ═══════════════════════════════════════════════════════════════════════════════
//  Settings
// ═══════════════════════════════════════════════════════════════════════════════
let HEAD_WEIGHT  = 0.60;   // 0 = only iris, 1 = only head pose
let SMOOTH_BETA  = 0.30;   // 1€ filter: lower → smoother
let SHOW_DEBUG   = false;

headWSlider.addEventListener("input", () => {
  HEAD_WEIGHT = headWSlider.value / 100;
  headWVal.textContent = headWSlider.value + "%";
});
smoothSlider.addEventListener("input", () => {
  SMOOTH_BETA = 1 - smoothSlider.value / 100;
  smoothVal.textContent = smoothSlider.value + "%";
});
showDebugCb.addEventListener("change", () => {
  SHOW_DEBUG = showDebugCb.checked;
});

// ═══════════════════════════════════════════════════════════════════════════════
//  Landmark indices
// ═══════════════════════════════════════════════════════════════════════════════
const IDX = {
  nose:    1,
  // Left eye (model perspective)
  lIris:   468, lInner: 133, lOuter:  33, lTop: 159, lBottom: 145,
  // Right eye
  rIris:   473, rInner: 362, rOuter: 263, rTop: 386, rBottom: 374,
  // Head pose estimation landmarks (2D→3D PnP-like)
  noseTip:    1,
  chin:     152,
  leftEyeOuter:  33,
  rightEyeOuter:263,
  leftMouth:   61,
  rightMouth: 291,
  forehead:    10,
  leftCheek:  234,
  rightCheek: 454,
};

// ═══════════════════════════════════════════════════════════════════════════════
//  1€ Filter  — adaptive low-pass for smooth + responsive gaze
//  Reference: Casiez et al. 2012 "1€ Filter"
// ═══════════════════════════════════════════════════════════════════════════════
class OneEuroFilter {
  constructor(minCutoff = 1.0, beta = 0.007, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta      = beta;
    this.dCutoff   = dCutoff;
    this.xPrev     = null;
    this.dxPrev    = 0;
    this.tPrev     = null;
  }

  _alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  filter(x, t) {
    if (this.tPrev === null) {
      this.xPrev = x;
      this.tPrev = t;
      return x;
    }
    const dt = Math.max(t - this.tPrev, 1e-6);

    // Derivative estimation with low-pass
    const dx     = (x - this.xPrev) / dt;
    const aDeriv = this._alpha(this.dCutoff, dt);
    const dxHat  = aDeriv * dx + (1 - aDeriv) * this.dxPrev;

    // Adaptive cutoff
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a      = this._alpha(cutoff, dt);
    const xHat   = a * x + (1 - a) * this.xPrev;

    this.xPrev  = xHat;
    this.dxPrev = dxHat;
    this.tPrev  = t;
    return xHat;
  }

  reset() {
    this.xPrev = null;
    this.tPrev = null;
    this.dxPrev = 0;
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Colour palette
// ═══════════════════════════════════════════════════════════════════════════════
function faceColor(i, a = 1) {
  const hues = [0, 210, 120, 45, 280, 170, 330, 60, 190, 310];
  return `hsla(${hues[i % hues.length]},90%,65%,${a})`;
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Geometry helpers
// ═══════════════════════════════════════════════════════════════════════════════
function mid(a, b)  { return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; }
function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

// ═══════════════════════════════════════════════════════════════════════════════
//  Head pose estimation from face landmarks (simplified 2D approach)
//  Returns { yaw, pitch } in approximate radians
// ═══════════════════════════════════════════════════════════════════════════════
function estimateHeadPose(lm) {
  // === YAW (left-right rotation) ===
  // Use ratio of nose-to-left-cheek vs nose-to-right-cheek distances
  const nose       = lm[IDX.noseTip];
  const leftCheek  = lm[IDX.leftCheek];
  const rightCheek = lm[IDX.rightCheek];
  const leftEye    = lm[IDX.leftEyeOuter];
  const rightEye   = lm[IDX.rightEyeOuter];

  const dLeft  = dist(nose, leftCheek);
  const dRight = dist(nose, rightCheek);
  // Ratio > 1 → face turned right, < 1 → face turned left
  // Map to approximate yaw angle (radians)
  const yawRatio = (dRight - dLeft) / (dRight + dLeft + 1e-6);
  const yaw = yawRatio * Math.PI * 0.9;  // scale to ~±80°

  // === PITCH (up-down rotation) ===
  // Use ratio of nose-to-forehead vs nose-to-chin
  const forehead = lm[IDX.forehead];
  const chin     = lm[IDX.chin];

  const dFore = dist(nose, forehead);
  const dChin = dist(nose, chin);
  const pitchRatio = (dChin - dFore) / (dChin + dFore + 1e-6);
  const pitch = pitchRatio * Math.PI * 0.7; // scale to ~±60°

  return { yaw, pitch };
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Iris offset calculation (normalised -0.5 … +0.5)
// ═══════════════════════════════════════════════════════════════════════════════
function eyeOffset(iris, inner, outer, top, bottom) {
  const cx = (inner.x + outer.x) / 2;
  const cy = (top.y + bottom.y) / 2;
  const w  = dist(inner, outer) || 1e-6;
  const h  = dist(top, bottom)  || 1e-6;
  return {
    ox: (iris.x - cx) / w,
    oy: (iris.y - cy) / h,
  };
}

function irisOffset(lm) {
  const L = eyeOffset(
    lm[IDX.lIris], lm[IDX.lInner], lm[IDX.lOuter], lm[IDX.lTop], lm[IDX.lBottom]
  );
  const R = eyeOffset(
    lm[IDX.rIris], lm[IDX.rInner], lm[IDX.rOuter], lm[IDX.rTop], lm[IDX.rBottom]
  );
  return { ox: (L.ox + R.ox) / 2, oy: (L.oy + R.oy) / 2 };
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Raw gaze feature vector  → [headYaw, headPitch, irisOx, irisOy]
//  Used for both uncalibrated display and calibration regression
// ═══════════════════════════════════════════════════════════════════════════════
function gazeFeatures(lm) {
  const head = estimateHeadPose(lm);
  const iris = irisOffset(lm);
  return { headYaw: head.yaw, headPitch: head.pitch, irisOx: iris.ox, irisOy: iris.oy };
}

/**
 * Uncalibrated gaze: blend head pose + iris offset, map to 0-1 screen coords.
 * headYaw ∈ ~[-1.4, 1.4] radians → map to [0,1]
 * irisOx  ∈ ~[-0.3, 0.3]         → map to [0,1]
 *
 * Sign fixes:
 *  - headYaw  negated: landmark 234 is image-LEFT (subject's RIGHT cheek),
 *    454 is image-RIGHT (subject's LEFT cheek) → raw ratio sign is opposite.
 *  - headPitch negated: looking UP makes dChin > dFore → positive ratio,
 *    but positive hy pushes the dot downward → must negate.
 *  - iris offsets are already correct (positive irisOx = iris shifts right
 *    in image = user looks LEFT → dot should go left on display via canvas
 *    scaleX(-1) mirror).
 */
function uncalibratedGaze(feat) {
  const hx = 0.5 - feat.headYaw  / Math.PI;   // head contribution (negated)
  const hy = 0.5 - feat.headPitch / Math.PI;   // head contribution (negated)
  const ix = 0.5 + feat.irisOx * 2.5;          // iris contribution (amplified)
  const iy = 0.5 + feat.irisOy * 3.0;

  return {
    x: HEAD_WEIGHT * hx + (1 - HEAD_WEIGHT) * ix,
    y: HEAD_WEIGHT * hy + (1 - HEAD_WEIGHT) * iy,
  };
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Calibration system  — 9-point affine regression
// ═══════════════════════════════════════════════════════════════════════════════

// 9 calibration positions (normalised 0-1 in video-container space)
const CALIB_POINTS = [
  { x: 0.50, y: 0.50 }, // centre
  { x: 0.10, y: 0.10 }, // TL
  { x: 0.90, y: 0.10 }, // TR
  { x: 0.10, y: 0.90 }, // BL
  { x: 0.90, y: 0.90 }, // BR
  { x: 0.50, y: 0.10 }, // TC
  { x: 0.50, y: 0.90 }, // BC
  { x: 0.10, y: 0.50 }, // ML
  { x: 0.90, y: 0.50 }, // MR
];

let calibData     = [];   // { features[], target{x,y} }
let calibCoeffs   = null; // { ax, bx, cx, dx, ex,  ay, by, cy, dy, ey }
let calibActive   = false;
let calibIndex    = 0;
let calibSamples  = [];   // collect multiple samples per point for averaging
const SAMPLES_PER_POINT = 20; // collect 20 frames per calibration point

btnCalibrate.addEventListener("click", startCalibration);
btnResetCal.addEventListener("click", () => {
  calibCoeffs = null;
  calibData   = [];
  calibStatusEl.textContent = "未校準";
  calibStatusEl.style.color = "#ddaa77";
  btnResetCal.disabled = true;
  // Reset all filters when calibration changes
  faceStates.length = 0;
});

function startCalibration() {
  calibData    = [];
  calibCoeffs  = null;
  calibActive  = true;
  calibIndex   = 0;
  calibSamples = [];
  calibOverlay.classList.remove("hidden");
  moveCalibTarget();
  calibMsg.textContent = "請注視紅色圓點，然後按空白鍵或點擊圓點";
}

function moveCalibTarget() {
  const p = CALIB_POINTS[calibIndex];
  calibTarget.style.left = (p.x * 100) + "%";
  calibTarget.style.top  = (p.y * 100) + "%";
  calibTarget.classList.remove("collecting");
  calibProgress.textContent = `${calibIndex} / ${CALIB_POINTS.length}`;
}

// Collect current gaze features for the current calibration point
function collectCalibSample() {
  if (!calibActive || !lastRawFeatures) return;
  calibSamples.push({ ...lastRawFeatures });

  if (calibSamples.length >= SAMPLES_PER_POINT) {
    // Average the collected samples
    const avg = { headYaw: 0, headPitch: 0, irisOx: 0, irisOy: 0 };
    for (const s of calibSamples) {
      avg.headYaw   += s.headYaw;
      avg.headPitch += s.headPitch;
      avg.irisOx    += s.irisOx;
      avg.irisOy    += s.irisOy;
    }
    const n = calibSamples.length;
    avg.headYaw   /= n;
    avg.headPitch /= n;
    avg.irisOx    /= n;
    avg.irisOy    /= n;

    calibData.push({ features: avg, target: CALIB_POINTS[calibIndex] });
    calibSamples = [];
    calibIndex++;

    if (calibIndex >= CALIB_POINTS.length) {
      finishCalibration();
    } else {
      moveCalibTarget();
    }
  } else {
    calibTarget.classList.add("collecting");
    calibProgress.textContent =
      `${calibIndex} / ${CALIB_POINTS.length}  (取樣 ${calibSamples.length}/${SAMPLES_PER_POINT})`;
  }
}

// Key / click to trigger sample collection burst
let collectingBurst = false;

function triggerCalibPoint() {
  if (!calibActive || collectingBurst) return;
  collectingBurst = true;
  calibSamples = [];
  calibTarget.classList.add("collecting");
  calibMsg.textContent = "正在收集樣本，請保持注視...";
}

document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && calibActive) {
    e.preventDefault();
    triggerCalibPoint();
  }
});
calibOverlay.addEventListener("click", () => {
  if (calibActive) triggerCalibPoint();
});

function finishCalibration() {
  calibActive = false;
  collectingBurst = false;
  calibOverlay.classList.add("hidden");
  calibCoeffs = solveAffine(calibData);
  calibStatusEl.textContent = "已校準 ✓";
  calibStatusEl.style.color = "#77dd77";
  btnResetCal.disabled = false;
  // Reset filters for fresh calibrated tracking
  faceStates.length = 0;
}

/**
 * Solve affine mapping from 4D feature space → 2D screen coords
 * using least-squares (normal equation): X * β = Y
 *
 * Features per sample: [headYaw, headPitch, irisOx, irisOy, 1 (bias)]
 * Target per sample:   [screenX, screenY]
 *
 * Returns coefficients for:
 *   screenX = ax*headYaw + bx*headPitch + cx*irisOx + dx*irisOy + ex
 *   screenY = ay*headYaw + by*headPitch + cy*irisOx + dy*irisOy + ey
 */
function solveAffine(data) {
  const n = data.length;
  if (n < 5) return null; // need at least 5 points for 5 unknowns

  // Build matrices
  // X: n×5,  Yx: n×1,  Yy: n×1
  const X  = [];
  const Yx = [];
  const Yy = [];

  for (const d of data) {
    const f = d.features;
    X.push([f.headYaw, f.headPitch, f.irisOx, f.irisOy, 1]);
    Yx.push(d.target.x);
    Yy.push(d.target.y);
  }

  // Solve via normal equation: β = (X^T X)^{-1} X^T Y
  const XtX = matMul(transpose(X), X);       // 5×5
  const XtXinv = invert5x5(XtX);
  if (!XtXinv) return null;

  const XtYx = matVecMul(transpose(X), Yx);  // 5×1
  const XtYy = matVecMul(transpose(X), Yy);

  const betaX = matVecMul5(XtXinv, XtYx);
  const betaY = matVecMul5(XtXinv, XtYy);

  return { bx: betaX, by: betaY };
}

function calibratedGaze(feat, coeffs) {
  const v = [feat.headYaw, feat.headPitch, feat.irisOx, feat.irisOy, 1];
  let x = 0, y = 0;
  for (let i = 0; i < 5; i++) {
    x += coeffs.bx[i] * v[i];
    y += coeffs.by[i] * v[i];
  }
  return { x, y };
}

// ── Tiny linear algebra helpers ──────────────────────────────────────────────
function transpose(M) {
  const rows = M.length, cols = M[0].length;
  const T = Array.from({ length: cols }, () => new Array(rows));
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++)
      T[j][i] = M[i][j];
  return T;
}

function matMul(A, B) {
  const ra = A.length, ca = A[0].length, cb = B[0].length;
  const C = Array.from({ length: ra }, () => new Array(cb).fill(0));
  for (let i = 0; i < ra; i++)
    for (let j = 0; j < cb; j++)
      for (let k = 0; k < ca; k++)
        C[i][j] += A[i][k] * B[k][j];
  return C;
}

function matVecMul(M, v) {
  // M is m×n matrix stored as array of rows, v is n-length array
  // Returns m-length array
  return M.map(row => row.reduce((s, val, j) => s + val * v[j], 0));
}

function matVecMul5(M, v) {
  // M is 5×5 matrix, v is 5-vector
  const r = [0, 0, 0, 0, 0];
  for (let i = 0; i < 5; i++)
    for (let j = 0; j < 5; j++)
      r[i] += M[i][j] * v[j];
  return r;
}

/**
 * Invert a 5×5 matrix using Gauss-Jordan elimination.
 */
function invert5x5(M) {
  const n = 5;
  // Augment with identity
  const A = M.map((row, i) => {
    const r = [...row];
    for (let j = 0; j < n; j++) r.push(i === j ? 1 : 0);
    return r;
  });

  for (let col = 0; col < n; col++) {
    // Pivot
    let maxRow = col, maxVal = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(A[r][col]) > maxVal) {
        maxVal = Math.abs(A[r][col]);
        maxRow = r;
      }
    }
    if (maxVal < 1e-12) return null; // singular
    [A[col], A[maxRow]] = [A[maxRow], A[col]];

    const pivot = A[col][col];
    for (let j = 0; j < 2 * n; j++) A[col][j] /= pivot;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = A[r][col];
      for (let j = 0; j < 2 * n; j++) A[r][j] -= factor * A[col][j];
    }
  }

  return A.map(row => row.slice(n));
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Per-face state (filters + tracking)
// ═══════════════════════════════════════════════════════════════════════════════
const faceStates = [];

function getFaceState(i) {
  if (!faceStates[i]) {
    faceStates[i] = {
      filterX: new OneEuroFilter(1.0, 0.007, 1.0),
      filterY: new OneEuroFilter(1.0, 0.007, 1.0),
    };
  }
  return faceStates[i];
}

// ═══════════════════════════════════════════════════════════════════════════════
//  MediaPipe setup
// ═══════════════════════════════════════════════════════════════════════════════
let faceLandmarker = null;
let lastRawFeatures = null; // used by calibration (first face only)

async function initMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numFaces: 10,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  });
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Camera
// ═══════════════════════════════════════════════════════════════════════════════
async function initCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
  });
  video.srcObject = stream;
  await new Promise((r) => (video.onloadedmetadata = r));
  video.play();
}

function syncCanvasSize() {
  const { videoWidth: w, videoHeight: h } = video;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width  = w;
    canvas.height = h;
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  FPS
// ═══════════════════════════════════════════════════════════════════════════════
let frameTimes = [];
function updateFPS(now) {
  frameTimes.push(now);
  frameTimes = frameTimes.filter((t) => t > now - 1000);
  fpsEl.textContent = frameTimes.length + " FPS";
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Draw helpers
// ═══════════════════════════════════════════════════════════════════════════════
const DOT_R = 14;

function drawGazeDot(gx, gy, color) {
  // Glow
  const grad = ctx.createRadialGradient(gx, gy, 2, gx, gy, DOT_R * 2.5);
  grad.addColorStop(0, color.replace(/[\d.]+\)$/, "0.5)"));
  grad.addColorStop(1, color.replace(/[\d.]+\)$/, "0)"));
  ctx.beginPath();
  ctx.arc(gx, gy, DOT_R * 2.5, 0, Math.PI * 2);
  ctx.fillStyle = grad;
  ctx.fill();

  // Filled circle
  ctx.beginPath();
  ctx.arc(gx, gy, DOT_R, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();

  // Ring
  ctx.strokeStyle = "rgba(255,255,255,0.7)";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawLine(x1, y1, x2, y2, color) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.strokeStyle = color.replace(/[\d.]+\)$/, "0.4)");
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawLabel(x, y, text, bg = "rgba(0,0,0,0.55)") {
  ctx.font = "bold 11px system-ui";
  const w = ctx.measureText(text).width + 10;
  ctx.fillStyle = bg;
  ctx.beginPath();
  ctx.roundRect(x - w / 2, y - 24, w, 18, 4);
  ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y - 15);
}

function drawDebugInfo(x, y, feat, color) {
  if (!SHOW_DEBUG) return;
  const lines = [
    `yaw: ${(feat.headYaw * 180 / Math.PI).toFixed(1)}°`,
    `pitch: ${(feat.headPitch * 180 / Math.PI).toFixed(1)}°`,
    `iris: (${feat.irisOx.toFixed(3)}, ${feat.irisOy.toFixed(3)})`,
  ];
  ctx.font = "10px monospace";
  ctx.textAlign = "left";
  lines.forEach((line, i) => {
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(x + 20, y + i * 14 - 6, ctx.measureText(line).width + 6, 14);
    ctx.fillStyle = color;
    ctx.fillText(line, x + 23, y + i * 14 + 4);
  });
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Main detection loop
// ═══════════════════════════════════════════════════════════════════════════════
function detect(timestamp) {
  requestAnimationFrame(detect);
  if (!faceLandmarker || video.readyState < 2) return;

  syncCanvasSize();
  const W = canvas.width;
  const H = canvas.height;
  const tSec = timestamp / 1000;

  const results = faceLandmarker.detectForVideo(video, timestamp);
  const faces   = results.faceLandmarks ?? [];

  updateFPS(timestamp);
  faceCountEl.textContent = `偵測到 ${faces.length} 人`;

  ctx.clearRect(0, 0, W, H);

  faces.forEach((lm, i) => {
    const feat = gazeFeatures(lm);

    // Save first face features for calibration
    if (i === 0) {
      lastRawFeatures = feat;
      // If in calibration collection mode, auto-collect
      if (calibActive && collectingBurst) {
        collectCalibSample();
      }
    }

    // Compute gaze (calibrated or uncalibrated)
    let gaze;
    if (calibCoeffs) {
      gaze = calibratedGaze(feat, calibCoeffs);
    } else {
      gaze = uncalibratedGaze(feat);
    }

    // 1€ filter
    const state = getFaceState(i);
    state.filterX.beta = SMOOTH_BETA;
    state.filterY.beta = SMOOTH_BETA;
    const sx = state.filterX.filter(gaze.x, tSec);
    const sy = state.filterY.filter(gaze.y, tSec);

    // Clamp
    const gx = Math.min(Math.max(sx * W, 0), W);
    const gy = Math.min(Math.max(sy * H, 0), H);

    // Face centre for line
    const nose = lm[IDX.nose];
    const fx = nose.x * W;
    const fy = nose.y * H;

    const color = faceColor(i);

    drawLine(fx, fy, gx, gy, color);
    drawGazeDot(gx, gy, color);
    drawLabel(fx, fy, `P${i + 1}`);
    drawDebugInfo(fx, fy + 10, feat, color);
  });

  // Clear states for disappeared faces
  for (let i = faces.length; i < faceStates.length; i++) {
    if (faceStates[i]) {
      faceStates[i].filterX.reset();
      faceStates[i].filterY.reset();
      faceStates[i] = null;
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Bootstrap
// ═══════════════════════════════════════════════════════════════════════════════
(async () => {
  try {
    statusEl.textContent = "正在啟動攝影機...";
    await initCamera();

    statusEl.textContent = "正在載入 AI 模型...";
    await initMediaPipe();

    statusEl.textContent = "就緒";
    statusEl.className = "status ready";
    btnCalibrate.disabled = false;

    requestAnimationFrame(detect);
  } catch (err) {
    console.error(err);
    statusEl.textContent = "錯誤：" + err.message;
    statusEl.className = "status error";
  }
})();
