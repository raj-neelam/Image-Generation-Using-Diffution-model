/*
 * Runs the ONNX models away from the page, so the page stays smooth.
 * Uses the graphics card (WebGPU) when there is a usable one, otherwise the
 * processor (WebAssembly, with several threads when the browser allows it).
 */

// When the page is opened by double-click, the page sends every file in here
// first, because browsers do not let such a page read files itself.
const offline = self.OFFLINE ? {} : null;
if (!offline) importScripts('sampler.js', '../vendor/onnxruntime/ort.webgpu.min.js');

const ROOT = offline ? '' : new URL('../../', self.location.href).href;
const RUNTIME = 'frontend/vendor/onnxruntime/ort-wasm-simd-threaded.asyncify';
const SLOW_GPU_MS = 1500;   // a graphics card slower than this is not worth using

const MODELS = {
  face:  { file: 'Models/ddpm_face_int8.onnx', schedule: 'Models/face_noise_schedule.json', size: 128, channels: 3, gpu: true },
  digit: { file: 'Models/ddpm_mnist_fp16.onnx',schedule: 'Models/noise_schedule.json',      size: 28,  channels: 1, gpu: false },
};

const loaded = {};
let useGpu = false;
let runtime = null;
let currentJob = 0;
let queue = Promise.resolve();

async function gpuIsUsable() {
  if (!self.navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    return !!adapter && !(adapter.info && adapter.info.isFallbackAdapter);
  } catch {
    return false;
  }
}

async function startRuntime() {
  const gpu = await gpuIsUsable();
  ort.env.wasm.wasmPaths = { mjs: fileUrl(RUNTIME + '.mjs', 'text/javascript'), wasm: fileUrl(RUNTIME + '.wasm', 'application/wasm') };
  ort.env.logLevel = 'error';
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(8, Math.max(1, Math.ceil((navigator.hardwareConcurrency || 2) / 2)))
    : 1;
  useGpu = gpu;
  postMessage({ type: 'runtime', gpu });
}

function fileUrl(path, type) {
  return offline ? URL.createObjectURL(new Blob([offline[path]], { type })) : ROOT + path;
}

async function download(path, onProgress) {
  if (offline) return offline[path];
  const url = ROOT + path;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.split('/').pop()} could not be loaded (${res.status})`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const bytes = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { bytes.set(c, at); at += c.length; }
  return bytes;
}

async function predictNoise(entry, x, t, label) {
  const { size, channels } = entry.cfg;
  const feeds = {
    x: new ort.Tensor('float32', x, [1, channels, size, size]),
    t: new ort.Tensor('int64', BigInt64Array.of(BigInt(t)), [1]),
  };
  if (channels === 1) feeds.label = new ort.Tensor('int64', BigInt64Array.of(BigInt(label)), [1]);
  const out = await entry.session.run(feeds);
  return out.noise_pred.data;
}

// One run to compile, one to time. Rejects a device that returns broken numbers.
async function warmUp(entry) {
  const { size, channels } = entry.cfg;
  const x = makeNormal(1)(channels * size * size);
  await predictNoise(entry, x, 999, 0);
  const start = performance.now();
  const out = await predictNoise(entry, x, 500, 0);
  if (!out.every(Number.isFinite)) throw new Error('the device returned invalid numbers');
  return performance.now() - start;
}

async function openSession(bytes, cfg, provider) {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [provider] });
  const entry = { cfg, session, provider };
  entry.msPerStep = await warmUp(entry);
  return entry;
}

function load(mode) {
  if (!loaded[mode]) {
    loaded[mode] = prepare(mode);
    loaded[mode].catch(() => { delete loaded[mode]; });   // allow another try
  }
  return loaded[mode];
}

async function prepare(mode) {
  const cfg = MODELS[mode];
  if (!runtime) {
    runtime = startRuntime();
    runtime.catch(() => { runtime = null; });
  }
  await runtime;
  const [bytes, raw] = await Promise.all([
    download(cfg.file, (got, total) => postMessage({ type: 'download', mode, got, total })),
    fetch(fileUrl(cfg.schedule, 'application/json')).then((r) => r.json()),
  ]);
  postMessage({ type: 'preparing', mode });

  let entry = null;
  if (cfg.gpu && useGpu) {
    try {
      entry = await openSession(bytes, cfg, 'webgpu');
      if (entry.msPerStep > SLOW_GPU_MS) {
        await entry.session.release();
        entry = null;
      }
    } catch (err) {
      console.warn('WebGPU was not usable, switching to the processor:', err);
      entry = null;
    }
  }
  if (!entry) entry = await openSession(bytes, cfg, 'wasm');
  entry.sch = prepareSchedule(raw);
  return entry;
}

function toPixels(data, { size, channels }) {
  const n = size * size;
  const px = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) px[i * 4 + c] = (data[(channels === 3 ? c : 0) * n + i] + 1) * 127.5;
    px[i * 4 + 3] = 255;
  }
  return px;
}

// Lets a waiting "stop" message through between two steps.
const pause = () => new Promise((done) => {
  const ch = new MessageChannel();
  ch.port1.onmessage = done;
  ch.port2.postMessage(0);
});

async function run({ job, mode, label, steps, seed }) {
  const entry = await load(mode);
  const { cfg, sch } = entry;
  const start = performance.now();
  const showEvery = Math.max(1, steps / 50);   // the page keeps 50 pictures
  let shownAt = 0;

  const options = {
    sch, steps, seed,
    size: cfg.channels * cfg.size * cfg.size,
    predict: (x, t) => predictNoise(entry, x, t, label),
    onStep: async ({ step, total, t, x, clean }) => {
      const now = performance.now();
      if (step % showEvery === 0 || step === 1 || step === total || now - shownAt > 250) {
        shownAt = now;
        const noisy = toPixels(x, cfg);
        const guess = toPixels(clean, cfg);
        postMessage({ type: 'frame', job, step, total, t, noisy, guess, elapsed: now - start },
          [noisy.buffer, guess.buffer]);
      }
      await pause();
      return job === currentJob;
    },
  };
  const result = steps >= sch.betas.length ? await sampleDDPM(options) : await sampleFast(options);
  postMessage({ type: 'finished', job, stopped: !result, elapsed: performance.now() - start });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'files') {
      Object.assign(offline, data.files);
    } else if (data.type === 'load') {
      const entry = await load(data.mode);
      postMessage({
        type: 'ready', mode: data.mode, provider: entry.provider,
        threads: ort.env.wasm.numThreads, msPerStep: entry.msPerStep,
      });
    } else if (data.type === 'run') {
      currentJob = data.job;
      const turn = queue.then(() => (data.job === currentJob ? run(data) : null));
      queue = turn.catch(() => {});   // one run at a time
      await turn;
    } else if (data.type === 'stop') {
      currentJob = 0;
    }
  } catch (err) {
    postMessage({ type: 'error', mode: data.mode, job: data.job, message: String(err.message || err) });
  }
};
