# Entorno de medición

| Componente | Valor |
|---|---|
| CPU | AMD Ryzen AI 9 365 w/ Radeon 880M (10 núcleos, 20 hilos) |
| GPU | AMD Radeon 880M integrada (RDNA 3, memoria compartida con la CPU) |
| RAM | 32 GB |
| Sistema | Windows 11 Home 10.0.26300 |
| Navegador de validación | Brave 1.100.62 (Chromium 158.0.8127.108) |
| Python | 3.15.0 (sistema); baselines en un venv con 3.12 o 3.13 |
| NumPy | 2.5.4 |

Para las mediciones finales usa Edge o Chrome. Brave reduce la precisión de
los temporizadores (Shields); si usas Brave, desactiva Shields en la página.
Anota aquí la versión exacta del navegador y de TensorFlow que uses:

- Navegador de medición: _______
- TensorFlow / Python del venv: _______
- tfjs: 4.22.0

## Datos de las corridas finales

- Navegador: Brave 1.100.62 (Chromium 158) con Shields desactivados.
- TensorFlow (Python): tensorflow-cpu 2.22.0, entorno en C:\ml.
- Corrida del navegador: 100 épocas; WebGPU propio con 5 repeticiones (3 en N=10^6, D=100); TF.js con 3 repeticiones.
- TF.js sincroniza cada época cuando N·(D+1) ≥ 5·10^6 (evita el reinicio del controlador, TDR).
