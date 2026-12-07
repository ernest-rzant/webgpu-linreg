// Regresión lineal con descenso de gradiente en WebGPU (sin librerías de ML).
import { wgsl, WG, ITEMS } from './shaders.js';

export class WebGPULinearRegression {
  // Pide el dispositivo y compila los tres pipelines. Devuelve ms de inicialización.
  async init() {
    const t0 = performance.now();
    if (!navigator.gpu) throw new Error('WebGPU no disponible en este navegador');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No se obtuvo un adaptador WebGPU');
    this.adapter = adapter;
    this.limits = adapter.limits;
    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      },
    });
    const dev = this.device;
    const module = dev.createShaderModule({ code: wgsl });
    const S = GPUShaderStage.COMPUTE;
    this.bgl = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: S, buffer: { type: 'uniform' } },
        { binding: 1, visibility: S, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: S, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: S, buffer: { type: 'storage' } },
        { binding: 4, visibility: S, buffer: { type: 'storage' } },
        { binding: 5, visibility: S, buffer: { type: 'storage' } },
      ],
    });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    const make = (entryPoint) =>
      dev.createComputePipelineAsync({ layout, compute: { module, entryPoint } });
    [this.pResidual, this.pGradient, this.pUpdate] = await Promise.all([
      make('residual'), make('gradient'), make('update'),
    ]);
    this.initMs = performance.now() - t0;
    return this.initMs;
  }

  // Copia X (Xt, (d+1) x n) e y a la GPU. Devuelve ms de transferencia.
  async upload(Xt, y, n, d1) {
    const dev = this.device;
    const bytes = Xt.byteLength;
    if (bytes > this.limits.maxStorageBufferBindingSize || bytes > this.limits.maxBufferSize) {
      throw new Error(`X (${(bytes / 2 ** 20).toFixed(0)} MiB) excede los límites de la GPU`);
    }
    this.release();
    const t0 = performance.now();
    const U = GPUBufferUsage;
    const mk = (size, usage) => dev.createBuffer({ size, usage });
    this.n = n; this.d1 = d1;
    this.chunks = Math.ceil(n / (WG * ITEMS));
    this.bXt = mk(bytes, U.STORAGE | U.COPY_DST);
    this.bY = mk(y.byteLength, U.STORAGE | U.COPY_DST);
    this.bTheta = mk(d1 * 4, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.bResid = mk(n * 4, U.STORAGE);
    this.bPartial = mk(d1 * this.chunks * 4, U.STORAGE);
    this.bParams = mk(16, U.UNIFORM | U.COPY_DST);
    this.bRead = mk(d1 * 4, U.MAP_READ | U.COPY_DST);
    dev.queue.writeBuffer(this.bXt, 0, Xt);
    dev.queue.writeBuffer(this.bY, 0, y);
    this.bind = dev.createBindGroup({
      layout: this.bgl,
      entries: [this.bParams, this.bXt, this.bY, this.bTheta, this.bResid, this.bPartial]
        .map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    await dev.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  }

  // Ejecuta `epochs` épocas desde θ = 0. Envía lotes de `batch` épocas por
  // submit (evita el límite de tiempo del sistema, TDR). Devuelve ms totales.
  async fit(epochs, alpha, batch = 50) {
    const dev = this.device;
    const params = new ArrayBuffer(16);
    new Uint32Array(params, 0, 3).set([this.n, this.d1, this.chunks]);
    new Float32Array(params, 12, 1)[0] = alpha / this.n;
    dev.queue.writeBuffer(this.bParams, 0, params);
    dev.queue.writeBuffer(this.bTheta, 0, new Float32Array(this.d1));
    await dev.queue.onSubmittedWorkDone();

    const groupsN = Math.ceil(this.n / WG);
    const groupsU = Math.ceil(this.d1 / 64);
    const t0 = performance.now();
    for (let done = 0; done < epochs; done += batch) {
      const count = Math.min(batch, epochs - done);
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, this.bind);
      for (let e = 0; e < count; e++) {
        pass.setPipeline(this.pResidual); pass.dispatchWorkgroups(groupsN);
        pass.setPipeline(this.pGradient); pass.dispatchWorkgroups(this.chunks, this.d1);
        pass.setPipeline(this.pUpdate);   pass.dispatchWorkgroups(groupsU);
      }
      pass.end();
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
    }
    return performance.now() - t0;
  }

  async readTheta() {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bTheta, 0, this.bRead, 0, this.d1 * 4);
    this.device.queue.submit([enc.finish()]);
    await this.bRead.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.bRead.getMappedRange().slice(0));
    this.bRead.unmap();
    return out;
  }

  release() {
    for (const k of ['bXt', 'bY', 'bTheta', 'bResid', 'bPartial', 'bParams', 'bRead']) {
      if (this[k]) { this[k].destroy(); this[k] = null; }
    }
  }
}
