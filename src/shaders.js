// Shaders WGSL del descenso de gradiente vectorizado:
//   r      = X·θ − y
//   grad   = Xᵀ·r
//   θ     := θ − (α/m)·grad
// Tres kernels por época. Entre kernels de un mismo compute pass,
// WebGPU garantiza la sincronización de los buffers de almacenamiento.

export const WG = 256;    // hilos por workgroup
export const ITEMS = 16;  // muestras por hilo en la reducción

const header = /* wgsl */ `
struct Params { n: u32, d1: u32, chunks: u32, scale: f32 };

@group(0) @binding(0) var<uniform> p: Params;                       // n, d+1, chunks, α/m
@group(0) @binding(1) var<storage, read> xt: array<f32>;            // (d+1) x n, fila 0 = sesgo
@group(0) @binding(2) var<storage, read> y: array<f32>;             // n
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;   // d+1
@group(0) @binding(4) var<storage, read_write> resid: array<f32>;   // n
@group(0) @binding(5) var<storage, read_write> partial: array<f32>; // (d+1) x chunks
`;

// Kernel 1: un hilo por muestra. Las lecturas de xt son contiguas entre hilos.
const residual = /* wgsl */ `
@compute @workgroup_size(${WG})
fn residual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  var acc = -y[i];
  for (var j = 0u; j < p.d1; j++) {
    acc += xt[j * p.n + i] * theta[j];
  }
  resid[i] = acc;
}
`;

// Kernel 2: workgroup (c, j) suma sobre un bloque de muestras el producto
// xt[j,i]·resid[i] y lo reduce en memoria compartida con un árbol binario.
const gradient = /* wgsl */ `
var<workgroup> sh: array<f32, ${WG}>;

@compute @workgroup_size(${WG})
fn gradient(@builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(workgroup_id) wid: vec3<u32>) {
  let c = wid.x;   // bloque de muestras
  let j = wid.y;   // característica
  let base = c * ${WG}u * ${ITEMS}u;
  var s = 0.0;
  for (var k = 0u; k < ${ITEMS}u; k++) {
    let i = base + k * ${WG}u + lid.x;
    if (i < p.n) { s += xt[j * p.n + i] * resid[i]; }
  }
  sh[lid.x] = s;
  workgroupBarrier();
  for (var st = ${WG / 2}u; st > 0u; st = st >> 1u) {
    if (lid.x < st) { sh[lid.x] += sh[lid.x + st]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { partial[j * p.chunks + c] = sh[0]; }
}
`;

// Kernel 3: un hilo por parámetro suma los bloques y actualiza θ.
const update = /* wgsl */ `
@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= p.d1) { return; }
  var g = 0.0;
  for (var c = 0u; c < p.chunks; c++) { g += partial[j * p.chunks + c]; }
  theta[j] = theta[j] - p.scale * g;
}
`;

export const wgsl = header + residual + gradient + update;
