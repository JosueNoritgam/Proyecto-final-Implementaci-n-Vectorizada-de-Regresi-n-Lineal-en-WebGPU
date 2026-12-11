# Regresión Lineal Vectorizada en WebGPU vs TensorFlow

## Estructura del Proyecto
- `src/shaders/linear_regression.wgsl`: Compute Shaders en WGSL (`compute_error`, `compute_gradient`, `update_theta`).
- `src/webgpu/LinearRegressionWebGPU.js`: Pipeline en JavaScript puro sin dependencias de ML.
- `index.html`: Interfaz web para ejecutar el benchmark de WebGPU Nativo vs TensorFlow.js.
- `python_baseline/benchmark_tf.py`: Script de referencia en TensorFlow (Python).
- `reporte/main.typ`: Artículo científico en formato Springer LNCS escrito en Typst.

## Cómo ejecutar
1. **Navegador (WebGPU vs TF.js):**
   Levanta un servidor local en la raíz del proyecto:
   ```bash
   python -m http.server 8000
   ```
   Abre `http://localhost:8000` en Chrome/Edge (con soporte WebGPU habilitado) y presiona **Ejecutar Benchmark Completo**.

2. **Python Baseline:**
   ```bash
   pip install tensorflow numpy
   python python_baseline/benchmark_tf.py
   ```

3. **Compilar el reporte en Typst:**
   ```bash
   typst compile reporte/main.typ reporte/main.pdf
   ```
