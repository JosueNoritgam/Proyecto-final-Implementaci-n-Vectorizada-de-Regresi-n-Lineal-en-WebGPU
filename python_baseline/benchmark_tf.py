import time
import numpy as np
import tensorflow as tf

def benchmark_tf(m, n, epochs=100, alpha=0.01):
    X = np.random.uniform(-1, 1, size=(m, n)).astype(np.float32)
    y = np.random.uniform(-1, 1, size=(m, 1)).astype(np.float32)

    X_tf = tf.constant(X)
    y_tf = tf.constant(y)
    theta = tf.Variable(tf.zeros((n, 1), dtype=tf.float32))

    @tf.function
    def train_step():
        pred = tf.matmul(X_tf, theta)
        err = pred - y_tf
        grad = tf.matmul(tf.transpose(X_tf), err) / float(m)
        theta.assign_sub(alpha * grad)

    # Warm-up
    train_step()

    t0 = time.perf_counter()
    for _ in range(epochs):
        train_step()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"N={m}, D={n} | Total: {elapsed_ms:.2f} ms | ms/epoch: {elapsed_ms/epochs:.4f}")

if __name__ == "__main__":
    print("Dispositivos disponibles:", tf.config.list_physical_devices())
    for m in [1000, 10000, 100000, 1000000]:
        benchmark_tf(m, 32)
