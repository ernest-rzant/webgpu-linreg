# Regresión lineal vectorizada en WebGPU

Descenso de gradiente para regresión lineal escrito en WGSL (WebGPU), con
benchmark contra TensorFlow.js (WebGPU y WebGL) y contra NumPy, TensorFlow y
PyTorch en CPU. Proyecto final del curso de Aprendizaje automático.

Cada época calcula, sobre la GPU:

    r = Xθ − y        (kernel `residual`, un hilo por muestra)
    g = Xᵀ r          (kernel `gradient`, reducción por árbol en memoria compartida)
    θ := θ − (α/m) g  (kernel `update`)

## Estructura

    src/shaders.js     shaders WGSL
    src/linreg.js      clase WebGPULinearRegression (JS puro, sin librerías de ML)
    src/data.js        datos sintéticos reproducibles, referencia CPU float64, MSE y R²
    bench/             página del benchmark (WebGPU propio, TF.js WebGPU/WebGL, JS CPU)
    python/            mismo generador de datos y baselines (NumPy, TF-CPU, PyTorch)
    analysis/          tablas, speedup, punto de equilibrio y figuras
    results/           CSV de resultados (se generan al ejecutar)
    docs/ENTORNO.md    hardware y versiones

## Cómo ejecutarlo

Requiere un navegador con WebGPU (Chrome o Edge recientes). No se necesita Node.

1. Servidor local, desde la raíz del repositorio:

        python -m http.server 8000

2. Abre `http://localhost:8000/bench/`, pulsa **Ejecutar** y al terminar
   **Descargar CSV**. Guarda el archivo como `results/browser_results.csv`.
   Los valores por defecto son N = 10³…10⁶, D = 2…100, 100 épocas, 5 repeticiones.

3. Baselines de Python (usa Python 3.12 o 3.13; TensorFlow no ofrece GPU en
   Windows nativo, así que se mide la versión CPU):

        python -m venv .venv
        .venv\Scripts\activate
        pip install -r requirements.txt
        cd python
        python baselines.py

4. Análisis:

        cd analysis
        python analyze.py

   Genera en `results/` las tablas de ms por época, precisión, speedup,
   punto de equilibrio y la figura de rendimiento. Para las figuras y datos
   del artículo ejecuta además `python article_assets.py`.

5. Costo fijo por envío (opcional): abre `http://localhost:8000/bench/latency.html`
   y pulsa Ejecutar. Mide 100 épocas con 1, 2, 4 y 10 envíos de comandos.

## Reproducibilidad

- Los datos se generan con una semilla fija (42). El mismo generador está en
  JavaScript y en Python y produce los mismos números.
- MSE y R² se calculan siempre en float64 con la misma función, a partir del
  θ que devuelve cada implementación (aritmética fp32 en el entrenamiento).
- Todas las implementaciones parten de θ = 0 y usan α = 0.1 durante 100 épocas.
- Las mediciones de WebGPU usan reloj de pared (`performance.now`) alrededor de
  `queue.onSubmittedWorkDone()`, con 5 épocas de calentamiento y la mediana de
  las repeticiones.
- Verificación del shader: en una Radeon 880M, θ difiere de la referencia
  float64 en menos de 1e-7 tras 30 a 60 épocas.

## Licencia

MIT.
