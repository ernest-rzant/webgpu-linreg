// Datos sintéticos reproducibles y referencia en CPU (float64).
// El mismo generador está portado a NumPy en python/data.py.
// Diseño de Xt: matriz (d+1) x n por filas (columna-mayor respecto de X).
// Fila 0 = sesgo (unos). Fila j = característica j. Índice: Xt[j*n + i].

// Hash de mulberry32 aplicado al contador k (sin estado, fácil de vectorizar).
function hash32(seed, k) {
  let a = (seed + Math.imul(k + 1, 0x6d2b79f5)) | 0;
  let t = Math.imul(a ^ (a >>> 15), a | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0);
}

// Normal estándar número k (Box-Muller, usa dos uniformes: 2k y 2k+1).
export function normalAt(seed, k) {
  const u1 = (hash32(seed, 2 * k) + 1) / 4294967296; // (0, 1]
  const u2 = hash32(seed, 2 * k + 1) / 4294967296;   // [0, 1)
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export const NOISE_STD = 0.1;

// y = Xθ + ruido. X ~ N(0,1). θ_true ~ N(0,1) con otra semilla.
export function makeDataset(n, d, seed = 42) {
  const d1 = d + 1;
  const Xt = new Float32Array(d1 * n);
  const y = new Float32Array(n);
  const thetaTrue = new Float64Array(d1);
  for (let j = 0; j < d1; j++) thetaTrue[j] = normalAt(seed + 1, j);
  Xt.fill(1, 0, n); // fila de sesgo
  for (let j = 1; j < d1; j++) {
    const off = (j - 1) * n;
    for (let i = 0; i < n; i++) Xt[j * n + i] = normalAt(seed, off + i);
  }
  const noiseOff = d * n;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < d1; j++) s += Xt[j * n + i] * thetaTrue[j];
    y[i] = s + NOISE_STD * normalAt(seed, noiseOff + i);
  }
  return { Xt, y, n, d, d1, thetaTrue };
}

// Descenso de gradiente de referencia en float64 (mismas fórmulas que la GPU).
export function cpuGradientDescent(Xt, y, n, d1, epochs, alpha) {
  const theta = new Float64Array(d1);
  const r = new Float64Array(n);
  const g = new Float64Array(d1);
  for (let e = 0; e < epochs; e++) {
    for (let i = 0; i < n; i++) r[i] = -y[i];
    for (let j = 0; j < d1; j++) {
      const t = theta[j], row = j * n;
      for (let i = 0; i < n; i++) r[i] += Xt[row + i] * t;
    }
    for (let j = 0; j < d1; j++) {
      let s = 0;
      const row = j * n;
      for (let i = 0; i < n; i++) s += Xt[row + i] * r[i];
      g[j] = s;
    }
    for (let j = 0; j < d1; j++) theta[j] -= (alpha / n) * g[j];
  }
  return theta;
}

// MSE y R² en float64. Es el único evaluador de todas las implementaciones.
export function evaluate(Xt, y, theta, n, d1) {
  let sse = 0, sum = 0;
  for (let i = 0; i < n; i++) sum += y[i];
  const mean = sum / n;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    let p = 0;
    for (let j = 0; j < d1; j++) p += Xt[j * n + i] * theta[j];
    const e = p - y[i];
    sse += e * e;
    sst += (y[i] - mean) * (y[i] - mean);
  }
  return { mse: sse / n, r2: 1 - sse / sst };
}

export function median(a) {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
