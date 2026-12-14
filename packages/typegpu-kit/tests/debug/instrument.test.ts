import { afterEach, describe, expect, it, vi } from 'vitest';
import { install } from '../../src/debug/gpuDebug.ts';
import { instrument } from '../../src/debug/instrument.ts';
import { createRecorder } from '../../src/debug/recorder.ts';

afterEach(() => {
  vi.unstubAllGlobals();
});

// Node has no WebGPU unless a test loads dawn.node, as a browser without it has none.
describe('without WebGPU', () => {
  it('patches nothing and reports nothing', () => {
    expect(typeof GPUCommandEncoder).toBe('undefined');

    const instrumentation = instrument();
    const recorder = createRecorder();
    instrumentation.start(recorder);
    instrumentation.stop();
    instrumentation[Symbol.dispose]();

    expect(recorder.bars()).toEqual([]);
  });

  it('installs and uninstalls, and refuses start() after destroy()', () => {
    const debug = install();
    expect(debug.running).toBe(false);
    debug.destroy();
    expect(() => debug.start()).toThrow(/destroyed/);
  });
});

describe('timestamp slot disposal', () => {
  it('destroys idle and in-flight timestamp slot resources when instrumentation is disposed', async () => {
    const destroyed: string[] = [];
    let resolveMap!: () => void;
    let mapCount = 0;

    class FakeQuerySet {
      destroy() {
        destroyed.push('querySet');
      }
    }
    class FakeBuffer {
      readonly kind: string;
      constructor(kind: string) {
        this.kind = kind;
      }
      mapAsync() {
        mapCount++;
        return new Promise<void>((resolve) => {
          resolveMap = resolve;
        });
      }
      getMappedRange() {
        return new BigUint64Array([1000n, 2000n]).buffer;
      }
      unmap() {}
      destroy() {
        destroyed.push(this.kind);
      }
    }
    class FakeComputePass {
      end() {}
      dispatchWorkgroups() {}
      dispatchWorkgroupsIndirect() {}
      setPipeline() {}
      setBindGroup() {}
      pushDebugGroup() {}
      popDebugGroup() {}
      insertDebugMarker() {}
    }
    class FakeRenderPass {
      end() {}
      draw() {}
      drawIndexed() {}
      drawIndirect() {}
      drawIndexedIndirect() {}
      executeBundles() {}
      setPipeline() {}
      setBindGroup() {}
      setVertexBuffer() {}
      setIndexBuffer() {}
      pushDebugGroup() {}
      popDebugGroup() {}
      insertDebugMarker() {}
    }
    class FakeEncoder {
      beginComputePass() {
        return new FakeComputePass();
      }
      beginRenderPass() {
        return new FakeRenderPass();
      }
      resolveQuerySet() {}
      copyBufferToBuffer() {}
      copyBufferToTexture() {}
      copyTextureToBuffer() {}
      copyTextureToTexture() {}
      clearBuffer() {}
      pushDebugGroup() {}
      popDebugGroup() {}
      insertDebugMarker() {}
      finish() {
        return {};
      }
    }
    class FakeQueue {
      submit(_buffers: Iterable<object>) {}
      writeBuffer() {}
      writeTexture() {}
      copyExternalImageToTexture() {}
      onSubmittedWorkDone() {
        return Promise.resolve();
      }
    }
    class FakeDevice {
      readonly features = new Set(['timestamp-query']);
      readonly queue = new FakeQueue();
      createCommandEncoder() {
        return new FakeEncoder();
      }
      createQuerySet() {
        return new FakeQuerySet();
      }
      createBuffer(desc: GPUBufferDescriptor) {
        return new FakeBuffer(desc.usage & 1 ? 'readback' : 'resolve');
      }
      createTexture() {
        return { createView: () => ({}) };
      }
      createShaderModule() {
        return {};
      }
      createComputePipeline() {
        return {};
      }
      createComputePipelineAsync() {
        return Promise.resolve({});
      }
      createRenderPipeline() {
        return {};
      }
      createRenderPipelineAsync() {
        return Promise.resolve({});
      }
      createBindGroup() {
        return {};
      }
    }
    class FakeAdapter {
      readonly features = new Set(['timestamp-query']);
      requestDevice() {
        return Promise.resolve(new FakeDevice());
      }
    }

    vi.stubGlobal('GPUBufferUsage', {
      MAP_READ: 1,
      COPY_SRC: 4,
      COPY_DST: 8,
      QUERY_RESOLVE: 512,
    });
    vi.stubGlobal('GPUMapMode', { READ: 1 });
    vi.stubGlobal('GPUAdapter', FakeAdapter);
    vi.stubGlobal('GPUDevice', FakeDevice);
    vi.stubGlobal('GPUCommandEncoder', FakeEncoder);
    vi.stubGlobal('GPUComputePassEncoder', FakeComputePass);
    vi.stubGlobal('GPURenderPassEncoder', FakeRenderPass);
    vi.stubGlobal('GPUQueue', FakeQueue);
    vi.stubGlobal(
      'GPUTexture',
      class {
        createView() {
          return {};
        }
      },
    );

    const instrumentation = instrument();
    const recorder = createRecorder();
    instrumentation.start(recorder);

    const device = new FakeDevice();
    // 1. Run one pass and let its slot return to the idle pool
    const enc1 = device.createCommandEncoder();
    enc1.beginComputePass().end();
    device.queue.submit([enc1.finish()]);
    await Promise.resolve();
    expect(mapCount).toBe(1);
    resolveMap();
    await Promise.resolve();
    expect(destroyed).toEqual([]);

    // Dispose while the slot is idle -> destroyed immediately
    instrumentation[Symbol.dispose]();
    expect(destroyed).toEqual(['querySet', 'resolve', 'readback']);

    // 2. Dispose while mapAsync is in flight -> destroyed once mapAsync settles
    destroyed.length = 0;
    const second = instrument();
    second.start(recorder);
    const enc2 = device.createCommandEncoder();
    enc2.beginComputePass().end();
    device.queue.submit([enc2.finish()]);
    await Promise.resolve();
    expect(mapCount).toBe(2);

    second[Symbol.dispose]();
    expect(destroyed).toEqual([]);
    resolveMap();
    await Promise.resolve();
    expect(destroyed).toEqual(['querySet', 'resolve', 'readback']);
  });
});
