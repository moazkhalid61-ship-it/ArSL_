// الاستنتاج بالـ JavaScript الصافي: CNN للحروف + BiLSTM للكلمات + استخراج الـ features (مطابق لـ extract_keypoints.py)
const relu = v => v > 0 ? v : 0, sig = v => 1 / (1 + Math.exp(-v));
function conv3(x, C, H, W, L) {
  const o = new Float32Array(L.cout * H * W);
  for (let k = 0; k < L.cout; k++) for (let y = 0; y < H; y++) for (let z = 0; z < W; z++) {
    let s = L.b[k];
    for (let c = 0; c < C; c++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      const iy = y + a - 1, ix = z + b - 1; if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
      s += x[(c * H + iy) * W + ix] * L.w[((k * C + c) * 3 + a) * 3 + b];
    }
    o[(k * H + y) * W + z] = relu(s);
  }
  return o;
}
function pool2(x, C, H, W) {
  const h = H >> 1, w = W >> 1, o = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++) for (let y = 0; y < h; y++) for (let z = 0; z < w; z++) {
    const b = (c * H + 2 * y) * W + 2 * z; o[(c * h + y) * w + z] = Math.max(x[b], x[b + 1], x[b + W], x[b + W + 1]);
  }
  return o;
}
function dense(x, L) {
  const o = new Float32Array(L.nout);
  for (let k = 0; k < L.nout; k++) { let s = L.b[k]; for (let i = 0; i < L.nin; i++) s += x[i] * L.w[k * L.nin + i]; o[k] = s; }
  return o;
}
function cnn(M, pix) {                                   // pix: Float32Array(img*img) قيم 0..1
  let x = pix, C = 1, H = M.img, W = M.img;
  for (const L of M.convs) { x = pool2(conv3(x, C, H, W, L), L.cout, H, W); C = L.cout; H >>= 1; W >>= 1; }
  return dense(dense(x, M.fcs[0]).map(relu), M.fcs[1]);
}
function lstmDir(seq, P, H, rev) {
  let h = new Float32Array(H), c = new Float32Array(H); const T = seq.length, n = seq[0].length;
  for (let s = 0; s < T; s++) {
    const x = seq[rev ? T - 1 - s : s], g = new Float32Array(4 * H);
    for (let r = 0; r < 4 * H; r++) {
      let v = P.b[r]; for (let i = 0; i < n; i++) v += P.wih[r * n + i] * x[i]; for (let j = 0; j < H; j++) v += P.whh[r * H + j] * h[j]; g[r] = v;
    }
    for (let j = 0; j < H; j++) { c[j] = sig(g[H + j]) * c[j] + sig(g[j]) * Math.tanh(g[2 * H + j]); h[j] = sig(g[3 * H + j]) * Math.tanh(c[j]); }
  }
  return h;
}
function lstm(M, seq) {                                  // seq: مصفوفة من Float32Array(153)
  return dense(Float32Array.from([...lstmDir(seq, M.fwd, M.H, false), ...lstmDir(seq, M.bwd, M.H, true)]), M.fc);
}
function softmax(z) { const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); }
const POSE_IDS = [0, 11, 12, 13, 14, 15, 16];
function frameFeatures(hands, pose) {                    // hands: [[{x,y,z}*21]...]  pose: [{x,y,z}*33] أو null
  const f = new Float32Array(153); let nose = null, sw = 1;
  if (pose) {
    const p = POSE_IDS.map(i => pose[i]); nose = p[0]; sw = Math.hypot(p[1].x - p[2].x, p[1].y - p[2].y) + 1e-6;
    p.forEach((q, k) => { f[3*k] = (q.x - nose.x) / sw; f[3*k+1] = (q.y - nose.y) / sw; f[3*k+2] = (q.z - nose.z) / sw; });
  }
  hands.slice().sort((a, b) => a[0].x - b[0].x).slice(0, 2).forEach((h, k) => {
    h.forEach((q, i) => { const o = 21 + 63 * k + 3 * i; f[o] = (q.x - h[0].x) / sw; f[o+1] = (q.y - h[0].y) / sw; f[o+2] = (q.z - h[0].z) / sw; });
    if (nose) { f[147+3*k] = (h[0].x - nose.x) / sw; f[147+3*k+1] = (h[0].y - nose.y) / sw; f[147+3*k+2] = (h[0].z - nose.z) / sw; }
  });
  return f;
}
if (typeof module !== "undefined") module.exports = { cnn, lstm, softmax, frameFeatures };
