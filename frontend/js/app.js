/* Page logic. The models run in engine.worker.js. */

const $ = (id) => document.getElementById(id);

const MODES = {
  face:  { size: 128, noun: 'face',  loadingText: 'Face model' },
  digit: { size: 28,  noun: 'digit', loadingText: 'Digit model' },
};
const SPEEDS = [
  { steps: 6,    name: 'Quick' },
  { steps: 14,   name: 'Standard' },
  { steps: 25,   name: 'Balanced' },
  { steps: 50,   name: 'Careful' },
  { steps: 100,  name: 'Fine' },
  { steps: 250,  name: 'Long' },
  { steps: 500,  name: 'Very long' },
  { steps: 1000, name: 'Original' },
];
const KEEP_FRAMES = 50;    // pictures kept for the slider
const SHELF_LIMIT = 24;

const state = {
  mode: 'face', view: 'guess', steps: 25, digit: 3,
  engines: {},             // what the worker reported for each model
  job: 0, running: false,
  current: null,           // the run shown on the main canvas
  shelf: [],
  replay: 0,
};

const canvas = $('canvas');
const ctx = canvas.getContext('2d');

// ── drawing ────────────────────────────────────────────────────────────────

function paint(target, frame, size, view) {
  target.canvas.width = target.canvas.height = size;
  target.putImageData(new ImageData(view === 'guess' ? frame.guess : frame.noisy, size, size), 0, 0);
}

function showFrame(index) {
  const run = state.current;
  if (!run || !run.frames.length) return;
  const i = Math.max(0, Math.min(index, run.frames.length - 1));
  const frame = run.frames[i];
  $('screen').classList.toggle('digit', run.mode === 'digit');
  paint(ctx, frame, MODES[run.mode].size, state.view);
  $('scrub').max = run.frames.length - 1;
  $('scrub').value = i;
  $('scrub-label').textContent = `Step ${frame.step} of ${frame.total}`;
}

function drawNoise(mode) {
  const size = MODES[mode].size;
  canvas.width = canvas.height = size;
  $('screen').classList.toggle('digit', mode === 'digit');
  const img = ctx.createImageData(size, size);
  for (let i = 0; i < img.data.length; i += 4) {
    const grey = Math.random() * 90;
    for (let c = 0; c < 3; c++) img.data[i + c] = mode === 'digit' ? grey : Math.random() * 90;
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

// ── labels and buttons ─────────────────────────────────────────────────────

function duration(ms) {
  if (ms < 950) return 'under 1 s';
  if (ms < 90000) return `about ${Math.round(ms / 1000)} s`;
  return `about ${Math.round(ms / 60000)} min`;
}

function refresh() {
  const { mode, running } = state;
  const engine = state.engines[mode];
  document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === mode));
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === state.view));
  document.querySelectorAll('[data-digit]').forEach((b) => b.setAttribute('aria-pressed', +b.dataset.digit === state.digit));
  document.querySelectorAll('[data-steps]').forEach((b) => {
    const steps = +b.dataset.steps;
    b.setAttribute('aria-checked', steps === state.steps);
    b.tabIndex = steps === state.steps ? 0 : -1;
    b.querySelector('.time').textContent = engine ? duration(steps * engine.msPerStep) : '';
  });
  $('digit-field').hidden = mode !== 'digit';

  const go = $('go');
  go.disabled = !engine;
  go.querySelector('use').setAttribute('href', running ? '#i-stop' : '#i-play');
  go.querySelector('span').textContent = running ? 'Stop' : `Generate ${MODES[mode].noun}`;

  const done = !running && state.current && state.current.frames.length > 0;
  $('save').disabled = !done;
  $('replay').disabled = !done;
  $('scrub').disabled = !done;
}

function engineText(engine) {
  if (engine.provider === 'webgpu') return 'on your graphics card';
  return engine.threads > 1 ? `on your processor with ${engine.threads} threads` : 'on your processor';
}

function setLoading(title, text, share, failed) {
  $('loading').hidden = title === null;
  if (title === null) return;
  $('loading-title').textContent = title;
  $('loading-text').textContent = text;
  $('loading-bar').style.transform = `scaleX(${share || 0})`;
  $('retry').hidden = !failed;
}

// ── worker ─────────────────────────────────────────────────────────────────

const byDoubleClick = location.protocol === 'file:';
let worker;

async function startWorker() {
  if (byDoubleClick) {
    worker = await workerFromOfflineCopy();
  } else {
    worker = new Worker('frontend/js/engine.worker.js');
  }
  worker.onmessage = ({ data }) => handlers[data.type](data);
  worker.onerror = (e) => setLoading('The page could not start', e.message || 'A script could not be loaded.', 0);
}

// A page opened by double-click may not read other files or start a worker from
// one. frontend/build_offline.py packs them as scripts, which it may load.
async function workerFromOfflineCopy() {
  const load = (src) => new Promise((done, fail) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = done;
    s.onerror = fail;
    document.head.append(s);
  });
  window.OFFLINE = {};
  await load('frontend/offline/index.js');
  const files = {};
  for (const [i, name] of window.OFFLINE.names.entries()) {
    setLoading('Opening the offline copy', `File ${i + 1} of ${window.OFFLINE.names.length}`, i / window.OFFLINE.names.length);
    await load(`frontend/offline/${i}.js`);
    const text = atob(window.OFFLINE.data);
    const bytes = new Uint8Array(text.length);
    for (let k = 0; k < text.length; k++) bytes[k] = text.charCodeAt(k);
    files[name] = bytes;
  }
  delete window.OFFLINE.data;
  const code = window.OFFLINE.code.flatMap((name) => [files[name], '\n']);
  const made = new Worker(URL.createObjectURL(new Blob(['self.OFFLINE = true;\n', ...code], { type: 'text/javascript' })));
  made.postMessage({ type: 'files', files });
  return made;
}

// Without a usable graphics card, several processor threads help a lot. They
// need two response headers, which the service worker adds after one reload.
async function enableThreads() {
  if (byDoubleClick || crossOriginIsolated || !('serviceWorker' in navigator) || sessionStorage.getItem('ddpm-threads')) return;
  sessionStorage.setItem('ddpm-threads', 'tried');
  try {
    await navigator.serviceWorker.register('coi-serviceworker.js');
    await navigator.serviceWorker.ready;
    location.reload();
  } catch (err) {
    console.warn('Staying on one processor thread:', err);
  }
}

const handlers = {
  runtime({ gpu }) {
    if (!gpu) enableThreads();
  },
  download({ mode, got, total }) {
    if (mode !== state.mode) return;
    const mb = (n) => (n / 1e6).toFixed(0);
    const known = total >= got;   // compressed responses report a smaller total
    setLoading(MODES[mode].loadingText, known ? `Downloading ${mb(got)} of ${mb(total)} MB` : `Downloading ${mb(got)} MB`, known ? got / total : 0);
  },
  preparing({ mode }) {
    if (mode === state.mode) setLoading(MODES[mode].loadingText, 'Preparing it for your device', 1);
  },
  ready(engine) {
    state.engines[engine.mode] = engine;
    if (engine.mode !== state.mode) return;
    setLoading(null);
    refresh();
    generate();
  },
  frame(msg) {
    const run = state.current;
    if (!run || msg.job !== run.job) return;
    const every = Math.max(1, msg.total / KEEP_FRAMES);
    const last = run.frames.at(-1);
    // Between two kept frames, the newest one only replaces itself.
    if (last && last.extra) run.frames.pop();
    msg.extra = msg.step % every !== 0 && msg.step !== 1 && msg.step !== msg.total;
    run.frames.push(msg);
    // The earliest guesses are still noise, so the last picture stays until a
    // face shows. The slider has them all afterwards.
    const tooEarly = state.view === 'guess' && msg.t > 750;
    if (!tooEarly) showFrame(run.frames.length - 1);
    const left = (msg.elapsed / msg.step) * (msg.total - msg.step);
    $('status').textContent = `Step ${msg.step} of ${msg.total}` + (tooEarly && msg.total > 100 ? ', still mostly noise' : '') + (left > 3000 ? `, ${duration(left)} left.` : '.');
  },
  finished({ job, stopped, elapsed }) {
    const run = state.current;
    if (!run || job !== run.job) return;
    state.running = false;
    const engine = state.engines[run.mode];
    const n = run.frames.length ? run.frames.at(-1).step : 0;
    if (stopped) {
      $('status').textContent = `Stopped at step ${n}.`;
    } else {
      engine.msPerStep = elapsed / n;
      $('status').textContent =
        `Made in ${(elapsed / 1000).toFixed(elapsed < 10000 ? 1 : 0)} s ${engineText(engine)}, ${Math.round(elapsed / n)} ms a step. Seed ${run.seed}.`;
      addToShelf(run);
    }
    refresh();
  },
  error({ mode, job, message }) {
    console.error(message);
    if (job) {
      if (!state.current || job !== state.current.job) return;
      state.running = false;
      $('status').textContent = `Generation failed: ${message}`;
      refresh();
    } else if (mode === state.mode) {
      setLoading('The model did not load', message, 0, true);
    }
  },
};
function loadMode(mode) {
  setLoading(MODES[mode].loadingText, 'Checking your device', 0);
  worker.postMessage({ type: 'load', mode });
}

// ── actions ────────────────────────────────────────────────────────────────

function readSeed() {
  if ($('new-seed').checked || $('seed').value === '') {
    $('seed').value = Math.floor(Math.random() * 1e9);
  }
  return Number($('seed').value);
}

function generate() {
  if (!state.engines[state.mode]) return;
  stopReplay();
  const run = { job: ++state.job, mode: state.mode, label: state.digit, steps: state.steps, seed: readSeed(), frames: [] };
  state.current = run;
  state.running = true;
  $('status').textContent = 'Starting from noise.';
  refresh();
  worker.postMessage({ type: 'run', job: run.job, mode: run.mode, label: run.label, steps: run.steps, seed: run.seed });
}

// Drops the run in progress, if there is one, without waiting for it.
function abandon() {
  stopReplay();
  if (state.running) worker.postMessage({ type: 'stop' });
  state.running = false;
}

function switchMode(mode) {
  if (mode === state.mode) return;
  abandon();
  state.mode = mode;
  state.current = null;
  $('scrub').max = 0;
  $('scrub-label').textContent = 'Step 0';
  $('status').textContent = '';
  drawNoise(mode);
  refresh();
  if (state.engines[mode]) {
    setLoading(null);
    generate();
  } else {
    if (worker) loadMode(mode);
  }
}

function stopReplay() {
  clearInterval(state.replay);
  state.replay = 0;
}

function replay() {
  stopReplay();
  let i = 0;
  const count = state.current.frames.length;
  showFrame(0);
  state.replay = setInterval(() => {
    showFrame(++i);
    if (i >= count - 1) stopReplay();
  }, Math.max(50, 2400 / count));
}

function save() {
  const run = state.current;
  const small = document.createElement('canvas');
  paint(small.getContext('2d'), run.frames.at(-1), MODES[run.mode].size, 'noisy');
  const big = document.createElement('canvas');
  big.width = big.height = run.mode === 'face' ? 512 : 560;
  const g = big.getContext('2d');
  g.imageSmoothingEnabled = run.mode === 'face';
  g.imageSmoothingQuality = 'high';
  g.drawImage(small, 0, 0, big.width, big.height);
  const a = document.createElement('a');
  a.href = big.toDataURL('image/png');
  a.download = `${run.mode === 'face' ? 'face' : 'digit-' + run.label}-${run.seed}.png`;
  a.click();
}

function addToShelf(run) {
  const btn = document.createElement('button');
  const name = run.mode === 'face' ? 'Face' : `Digit ${run.label}`;
  btn.title = `${name}, seed ${run.seed}, ${run.steps} steps`;
  btn.setAttribute('aria-label', `Show ${btn.title}`);
  const c = document.createElement('canvas');
  if (run.mode === 'digit') btn.className = 'digit';
  paint(c.getContext('2d'), run.frames.at(-1), MODES[run.mode].size, 'noisy');
  btn.append(c);
  btn.onclick = () => {
    if (!state.engines[run.mode]) return;
    abandon();
    setLoading(null);
    Object.assign(state, { mode: run.mode, digit: run.label, steps: run.steps, current: run });
    $('seed').value = run.seed;
    $('status').textContent = `${name}, seed ${run.seed}, ${run.steps} steps.`;
    showFrame(run.frames.length - 1);
    refresh();
  };
  $('shelf').prepend(btn);
  state.shelf.unshift(btn);
  if (state.shelf.length > SHELF_LIMIT) state.shelf.pop().remove();
  $('made').hidden = false;
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem('ddpm-theme', theme);
  $('theme').querySelector('span').textContent = theme === 'dark' ? 'Light theme' : 'Dark theme';
}

// ── wiring ─────────────────────────────────────────────────────────────────

for (let d = 0; d < 10; d++) {
  const b = document.createElement('button');
  b.textContent = d;
  b.dataset.digit = d;
  b.onclick = () => { state.digit = d; refresh(); generate(); };
  $('digits').append(b);
}
SPEEDS.forEach(({ steps, name }, i) => {
  const b = document.createElement('button');
  b.setAttribute('role', 'radio');
  b.dataset.steps = steps;
  const count = document.createElement('small');
  count.textContent = `${steps} steps`;
  const time = document.createElement('small');
  time.className = 'time';
  b.append(name, count, time);
  b.onclick = () => { state.steps = steps; refresh(); };
  b.onkeydown = (e) => {
    const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!move) return;
    e.preventDefault();
    const next = $('speeds').children[(i + move + SPEEDS.length) % SPEEDS.length];
    next.click();
    next.focus();
  };
  $('speeds').append(b);
});

document.querySelectorAll('[data-mode]').forEach((b) => { b.onclick = () => switchMode(b.dataset.mode); });
document.querySelectorAll('[data-view]').forEach((b) => {
  b.onclick = () => { state.view = b.dataset.view; refresh(); showFrame(+$('scrub').value); };
});
$('go').onclick = () => (state.running ? worker.postMessage({ type: 'stop' }) : generate());
$('replay').onclick = replay;
$('save').onclick = save;
$('retry').onclick = () => loadMode(state.mode);
$('scrub').oninput = (e) => { stopReplay(); showFrame(+e.target.value); };
$('seed').oninput = (e) => {
  e.target.value = e.target.value.replace(/\D/g, '');
  $('new-seed').checked = false;
};
$('theme').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

setTheme(document.documentElement.dataset.theme);
drawNoise('face');
refresh();
startWorker().then(() => loadMode(state.mode), (err) => {
  console.error(err);
  setLoading('No offline copy yet', 'To open this page by double-click, run "python frontend/build_offline.py" once. The published page needs nothing.', 0);
});
