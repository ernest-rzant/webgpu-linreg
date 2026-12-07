import { WebGPULinearRegression } from '../src/linreg.js';
import { makeDataset, cpuGradientDescent, evaluate, median } from '../src/data.js';

const $ = (id) => document.getElementById(id);
const rows = [];
const COLS = ['impl', 'n', 'd', 'epochs', 'init_ms', 'transfer_ms', 'fit_ms', 'ms_per_epoch', 'mse', 'r2', 'error'];

const parseList = (s) => s.split(',').map((v) => Number(v.trim())).filter((v) => v > 0);
const status = (s) => { $('status').textContent = s; };
const pause = () => new Promise((r) => setTimeout(r, 0));

function addRow(r) {
  rows.push(r);
  $('csv').disabled = false;   // se puede descargar lo medido hasta el momento
  const tr = document.createElement('tr');
  tr.innerHTML = COLS.map((c) => {
    const v = r[c];
    return `<td>${typeof v === 'number' ? (Number.isInteger(v) ? v : v.toPrecision(5)) : (v ?? '')}</td>`;
  }).join('');
  let t = $('table');
  if (!t) {
    $('out').innerHTML = `<table id="table"><tr>${COLS.map((c) => `<th>${c}</th>`).join('')}</tr></table>`;
    t = $('table');
  }
  t.appendChild(tr);
}

// ---------- Implementaciones. Cada una devuelve {init, transfer, fit(), theta(), free()} ----------

async function makeWebGPU(ds) {
  if (!makeWebGPU.model) {
    const m = new WebGPULinearRegression();
    makeWebGPU.initMs = await m.init();
    makeWebGPU.model = m;
  }
  const m = makeWebGPU.model;
  const transfer = await m.upload(ds.Xt, ds.y, ds.n, ds.d1);
  return {
    init: makeWebGPU.initMs, transfer,
    fit: (e, a) => m.fit(e, a),
    theta: () => m.readTheta(),
    free: () => m.release(),
  };
}

function makeTF(backend) {
  const state = { initMs: null };
  return async (ds) => {
    // El backend se activa en CADA llamada: otra implementación pudo cambiarlo.
    const t00 = performance.now();
    const ok = await tf.setBackend(backend);
    await tf.ready();
    if (!ok || tf.getBackend() !== backend) {
      throw new Error(`TF.js no pudo activar el backend ${backend} (activo: ${tf.getBackend()})`);
    }
    if (state.initMs === null) {
      tf.tidy(() => tf.ones([8, 8]).matMul(tf.ones([8, 8]))).dataSync(); // compila un kernel
      state.initMs = performance.now() - t00;
    }
    const t0 = performance.now();
    // Xt (d1 x n) se usa tal cual: r = θᵀXt − y ; g = r·Xtᵀ
    const Xt = tf.tensor2d(ds.Xt, [ds.d1, ds.n]);
    const y = tf.tensor2d(ds.y, [1, ds.n]);
    await Xt.data(); await y.data();
    const transfer = performance.now() - t0;
    let theta = null;
    return {
      init: state.initMs, transfer,
      fit: async (epochs, alpha) => {
        if (theta) theta.dispose();
        theta = tf.variable(tf.zeros([1, ds.d1]));
        const t1 = performance.now();
        // Con datos grandes TF.js acumula lotes de operaciones muy largos y el
        // controlador puede reiniciarse (TDR, ~2 s). Se sincroniza cada época.
        const syncEach = ds.n * ds.d1 >= 5e6;
        for (let e = 0; e < epochs; e++) {
          tf.tidy(() => {
            const r = theta.matMul(Xt).sub(y);                       // [1, n]
            const g = r.matMul(Xt, false, true).mul(alpha / ds.n);   // [1, d1]
            theta.assign(theta.sub(g));
          });
          if (syncEach) await theta.data();
        }
        await theta.data();
        return performance.now() - t1;
      },
      theta: async () => Float32Array.from(await theta.data()),
      free: () => { Xt.dispose(); y.dispose(); if (theta) theta.dispose(); },
    };
  };
}

async function makeJsCpu(ds) {
  let th = null;
  return {
    init: 0, transfer: 0,
    fit: async (e, a) => {
      const t0 = performance.now();
      th = cpuGradientDescent(ds.Xt, ds.y, ds.n, ds.d1, e, a);
      return performance.now() - t0;
    },
    theta: async () => th,
    free: () => {},
  };
}

const IMPLS = {
  'webgpu': makeWebGPU,
  'tfjs-webgpu': makeTF('webgpu'),
  'tfjs-webgl': makeTF('webgl'),
  'js-cpu': makeJsCpu,
};

// ---------- Ejecución ----------

async function run() {
  rows.length = 0; $('out').innerHTML = '';
  $('run').disabled = true; $('csv').disabled = true;
  const ns = parseList($('ns').value), dsList = parseList($('ds').value);
  const epochs = Number($('epochs').value), reps = Number($('reps').value), alpha = Number($('alpha').value);
  const selected = Object.keys(IMPLS).filter((k) => $('i-' + k).checked);

  for (const n of ns) {
    for (const d of dsList) {
      status(`Generando datos n=${n}, d=${d}...`); await pause();
      let ds;
      try { ds = makeDataset(n, d); } catch (e) {
        addRow({ impl: 'datos', n, d, epochs, error: String(e.message || e) }); continue;
      }
      for (const name of selected) {
        status(`n=${n}, d=${d}: ${name}`); await pause();
        const base = { impl: name, n, d, epochs };
        let impl = null;
        try {
          impl = await IMPLS[name](ds);
          await impl.fit(Math.min(5, epochs), alpha);            // calentamiento
          const times = [];
          for (let r = 0; r < reps; r++) times.push(await impl.fit(epochs, alpha));
          const theta = await impl.theta();
          const { mse, r2 } = evaluate(ds.Xt, ds.y, theta, n, ds.d1);
          const fit = median(times);
          addRow({ ...base, init_ms: impl.init, transfer_ms: impl.transfer, fit_ms: fit, ms_per_epoch: fit / epochs, mse, r2 });
        } catch (e) {
          addRow({ ...base, error: String(e.message || e).slice(0, 120) });
        } finally {
          if (impl) impl.free();
        }
      }
    }
  }
  status('Terminado'); $('run').disabled = false; $('csv').disabled = false;
}

async function showEnv() {
  const lines = [`userAgent: ${navigator.userAgent}`];
  try {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    lines.push(`GPU: ${a.info.vendor} ${a.info.architecture} ${a.info.description || ''}`);
    lines.push(`maxBufferSize: ${a.limits.maxBufferSize}  maxStorageBufferBindingSize: ${a.limits.maxStorageBufferBindingSize}`);
  } catch (e) { lines.push('WebGPU: ' + e.message); }
  lines.push(`tfjs: ${typeof tf !== 'undefined' ? tf.version.tfjs : 'no cargado'}`);
  $('env').textContent = lines.join('\n');
}

$('run').onclick = run;
$('csv').onclick = () => {
  const text = [COLS.join(',')].concat(rows.map((r) => COLS.map((c) => r[c] ?? '').join(','))).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  a.download = 'browser_results.csv'; a.click();
};
showEnv();
