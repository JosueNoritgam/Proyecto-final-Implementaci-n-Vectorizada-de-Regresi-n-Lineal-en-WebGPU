// Pipeline en JavaScript puro para Regresión Lineal en WebGPU
export class LinearRegressionWebGPU {
    constructor(device, shaderCode) {
        this.device = device;
        this.shaderCode = shaderCode;
        this.pipelines = {};
    }

    async init() {
        const t0 = performance.now();
        const shaderModule = this.device.createShaderModule({
            code: this.shaderCode
        });

        this.bindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ]
        });

        const pipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.bindGroupLayout]
        });

        this.pipelines.error = this.device.createComputePipeline({
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: 'compute_error' }
        });

        this.pipelines.gradient = this.device.createComputePipeline({
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: 'compute_gradient' }
        });

        this.pipelines.update = this.device.createComputePipeline({
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: 'update_theta' }
        });

        return performance.now() - t0; // Tiempo de compilación/warm-up
    }

    async fit(X_flat, y_vec, m, n, alpha = 0.01, epochs = 100) {
        const tTransferStart = performance.now();

        // Uniform Buffer: m, n, alpha, inv_m
        const paramsData = new ArrayBuffer(16);
        const view = new DataView(paramsData);
        view.setUint32(0, m, true);
        view.setUint32(4, n, true);
        view.setFloat32(8, alpha, true);
        view.setFloat32(12, 1.0 / m, true);

        const paramsBuffer = this.device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });
        this.device.queue.writeBuffer(paramsBuffer, 0, paramsData);

        const xBuffer = this.device.createBuffer({
            size: X_flat.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        this.device.queue.writeBuffer(xBuffer, 0, X_flat);

        const yBuffer = this.device.createBuffer({
            size: y_vec.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        this.device.queue.writeBuffer(yBuffer, 0, y_vec);

        const thetaBuffer = this.device.createBuffer({
            size: n * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        });

        const errorBuffer = this.device.createBuffer({
            size: m * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        });

        const gradBuffer = this.device.createBuffer({
            size: n * 4,
            usage: GPUBufferUsage.STORAGE
        });

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: paramsBuffer } },
                { binding: 1, resource: { buffer: xBuffer } },
                { binding: 2, resource: { buffer: yBuffer } },
                { binding: 3, resource: { buffer: thetaBuffer } },
                { binding: 4, resource: { buffer: errorBuffer } },
                { binding: 5, resource: { buffer: gradBuffer } },
            ]
        });

        await this.device.queue.onSubmittedWorkDone();
        const transferTimeMs = performance.now() - tTransferStart;

        const wgError = Math.ceil(m / 256);
        const wgUpdate = Math.ceil(n / 256);

        const tTrainStart = performance.now();
        for (let e = 0; e < epochs; e++) {
            const encoder = this.device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setBindGroup(0, bindGroup);

            // 1. Error
            pass.setPipeline(this.pipelines.error);
            pass.dispatchWorkgroups(wgError, 1, 1);

            // 2. Gradiente (1 workgroup por característica en Y)
            pass.setPipeline(this.pipelines.gradient);
            pass.dispatchWorkgroups(1, n, 1);

            // 3. Update theta
            pass.setPipeline(this.pipelines.update);
            pass.dispatchWorkgroups(wgUpdate, 1, 1);

            pass.end();
            this.device.queue.submit([encoder.finish()]);
        }
        await this.device.queue.onSubmittedWorkDone();
        const trainTimeMs = performance.now() - tTrainStart;

        // Leer theta final
        const readBuffer = this.device.createBuffer({
            size: n * 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        const copyEncoder = this.device.createCommandEncoder();
        copyEncoder.copyBufferToBuffer(thetaBuffer, 0, readBuffer, 0, n * 4);
        this.device.queue.submit([copyEncoder.finish()]);
        await readBuffer.mapAsync(GPUMapMode.READ);
        const thetaResult = new Float32Array(readBuffer.getMappedRange().slice(0));
        readBuffer.unmap();

        // Liberar memoria
        [paramsBuffer, xBuffer, yBuffer, thetaBuffer, errorBuffer, gradBuffer, readBuffer].forEach(b => b.destroy());

        return {
            theta: thetaResult,
            transferTimeMs,
            trainTimeMs,
            msPerEpoch: trainTimeMs / epochs
        };
    }
}
