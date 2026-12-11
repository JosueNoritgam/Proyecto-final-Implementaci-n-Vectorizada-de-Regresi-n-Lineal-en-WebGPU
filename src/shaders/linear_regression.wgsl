// Compute Shaders en WGSL para Regresión Lineal Vectorizada
// Ecuación de actualización: theta := theta - (alpha / m) * X^T * (X * theta - y)

struct Params {
    m : u32,        // Número de instancias (filas)
    n : u32,        // Número de características (columnas, incluyendo bias)
    alpha : f32,    // Tasa de aprendizaje
    inv_m : f32,    // 1.0 / f32(m)
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> X : array<f32>;       // Matriz m x n (row-major)
@group(0) @binding(2) var<storage, read> y : array<f32>;       // Vector m x 1
@group(0) @binding(3) var<storage, read_write> theta : array<f32>; // Vector n x 1
@group(0) @binding(4) var<storage, read_write> error : array<f32>; // Vector m x 1 (X*theta - y)
@group(0) @binding(5) var<storage, read_write> grad : array<f32>;  // Vector n x 1

const WORKGROUP_SIZE : u32 = 256u;
var<workgroup> shared_sum : array<f32, 256>;

// Kernel 1: Calcular el vector de error: error[i] = dot(X[i, :], theta) - y[i]
@compute @workgroup_size(256)
fn compute_error(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let row = global_id.x;
    if (row >= params.m) {
        return;
    }

    var pred : f32 = 0.0;
    let offset = row * params.n;
    for (var j : u32 = 0u; j < params.n; j = j + 1u) {
        pred = pred + X[offset + j] * theta[j];
    }
    error[row] = pred - y[row];
}

// Kernel 2: Calcular el gradiente X^T * error usando reducción paralela en memoria compartida
// Cada workgroup calcula la suma parcial para una característica j (global_id.y)
@compute @workgroup_size(256)
fn compute_gradient(
    @builtin(global_invocation_id) global_id : vec3<u32>,
    @builtin(local_invocation_id) local_id : vec3<u32>,
    @builtin(workgroup_id) wg_id : vec3<u32>
) {
    let tid = local_id.x;
    let col = wg_id.y; // Característica j
    if (col >= params.n) {
        return;
    }

    var local_acc : f32 = 0.0;
    var i = global_id.x;
    let stride = 256u * 1u; // Si se despachan múltiples workgroups en X, usar atomics o 2da pasada

    // Reducción por bloques para la columna 'col'
    // Nota: Para simplicidad y exactitud en fp32 sin atomics de flotante,
    // cada workgroup en Y procesa toda la columna mediante stride.
    var idx = tid;
    while (idx < params.m) {
        local_acc = local_acc + X[idx * params.n + col] * error[idx];
        idx = idx + WORKGROUP_SIZE;
    }

    shared_sum[tid] = local_acc;
    workgroupBarrier();

    // Reducción en árbol dentro del workgroup
    var s : u32 = WORKGROUP_SIZE / 2u;
    while (s > 0u) {
        if (tid < s) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        grad[col] = shared_sum[0] * params.inv_m;
    }
}

// Kernel 3: Actualizar parámetros theta := theta - alpha * grad
@compute @workgroup_size(256)
fn update_theta(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let j = global_id.x;
    if (j >= params.n) {
        return;
    }
    theta[j] = theta[j] - params.alpha * grad[j];
}
