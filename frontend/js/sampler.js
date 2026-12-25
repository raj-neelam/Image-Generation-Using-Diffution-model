/*
 * Sampling maths. No model or page code here, so it can be read on its own.
 *
 * Both samplers use the same trained network. They only differ in how many
 * times they call it:
 *   sampleDDPM  the original loop, one call for every one of the 1000 steps
 *   sampleFast  DPM-Solver++ (2M, stochastic), which takes larger steps by
 *               using the previous prediction to correct the current one
 */

// Seeded random numbers, so the same seed always gives the same image.
function makeNormal(seed) {
  let s = seed >>> 0;
  const uniform = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let r = Math.imul(s ^ (s >>> 15), 1 | s);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
  return (n) => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 2) {
      const mag = Math.sqrt(-2 * Math.log(uniform() || 1e-10));
      const ang = 2 * Math.PI * uniform();
      out[i] = mag * Math.cos(ang);
      if (i + 1 < n) out[i + 1] = mag * Math.sin(ang);
    }
    return out;
  };
}

// From the saved schedule: signal level a, noise level s, and log(a / s).
function prepareSchedule(raw) {
  const a = raw.alphas_cumprod.map(Math.sqrt);
  const s = raw.alphas_cumprod.map((v) => Math.sqrt(1 - v));
  return { betas: raw.betas, a, s, logSnr: a.map((v, i) => Math.log(v / s[i])) };
}

// Picks which of the 1000 trained timesteps to visit. The first call gives the
// overall colours. The timesteps after it, where the image is still almost pure
// noise, are skipped: the rest start where noise is 15 times the signal, and
// get closer together near the end, where fine detail appears.
// Long runs have calls to spare, so they spread evenly over all timesteps:
// 500 steps means every second one.
const START_RATIO = 15;
const EVEN_FROM = 200;
function pickTimesteps(sch, count) {
  const T = sch.a.length;
  if (count >= EVEN_FROM) {
    const even = Array.from({ length: count }, (_, i) => Math.round(T - 1 - i * T / count));
    even[count - 1] = 0;
    return even;
  }
  const ratio = sch.a.map((v, i) => sch.s[i] / v);
  const hi = START_RATIO ** (1 / 7);
  const lo = ratio[3] ** (1 / 7);
  const picked = new Set([T - 1]);
  for (let i = 0; i < count - 1; i++) {
    const target = (hi + (lo - hi) * i / (count - 2)) ** 7;
    let j = 0;
    while (j < T - 1 && ratio[j + 1] < target) j++;
    const next = Math.min(j + 1, T - 1);
    picked.add(target - ratio[j] <= ratio[next] - target ? j : next);
  }
  for (let t = 4; picked.size < count; t++) picked.add(t);   // two targets can round to one timestep
  return [...picked].sort((p, q) => q - p);
}

// The model predicts the noise. Removing it gives a guess of the clean image.
function cleanGuess(x, eps, a, s) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    out[i] = Math.max(-1, Math.min(1, (x[i] - s * eps[i]) / a));
  }
  return out;
}

/*
 * predict(x, t) returns the predicted noise.
 * onStep({ step, total, t, x, clean }) returns false to stop early.
 */
async function sampleFast({ predict, sch, size, steps, seed, onStep }) {
  const normal = makeNormal(seed);
  const ts = pickTimesteps(sch, steps);
  let x = normal(size);
  let previous = null;
  let previousH = 0;

  for (let i = 0; i < ts.length; i++) {
    const t = ts[i];
    const clean = cleanGuess(x, await predict(x, t), sch.a[t], sch.s[t]);
    const last = i === ts.length - 1;

    if (last) {
      x = clean;
    } else {
      const u = ts[i + 1];
      const h = sch.logSnr[u] - sch.logSnr[t];
      const c = previous ? h / (2 * previousH) : 0;
      const keep = (sch.s[u] / sch.s[t]) * Math.exp(-h);
      const pull = sch.a[u] * -Math.expm1(-2 * h);
      const fresh = sch.s[u] * Math.sqrt(-Math.expm1(-2 * h));
      const z = normal(size);
      const next = new Float32Array(size);
      for (let k = 0; k < size; k++) {
        const guess = previous ? (1 + c) * clean[k] - c * previous[k] : clean[k];
        next[k] = keep * x[k] + pull * guess + fresh * z[k];
      }
      x = next;
      previous = clean;
      previousH = h;
    }
    if (await onStep({ step: i + 1, total: ts.length, t, x, clean }) === false) return null;
  }
  return x;
}

async function sampleDDPM({ predict, sch, size, seed, onStep }) {
  const normal = makeNormal(seed);
  const T = sch.betas.length;
  let x = normal(size);

  for (let t = T - 1; t >= 0; t--) {
    const eps = await predict(x, t);
    const beta = sch.betas[t];
    const scale = 1 / Math.sqrt(1 - beta);
    const coeff = beta / sch.s[t];
    const sigma = Math.sqrt(beta);
    const z = t > 0 ? normal(size) : null;
    const clean = cleanGuess(x, eps, sch.a[t], sch.s[t]);
    const next = new Float32Array(size);
    for (let k = 0; k < size; k++) {
      next[k] = scale * (x[k] - coeff * eps[k]) + (z ? sigma * z[k] : 0);
    }
    x = next;
    if (await onStep({ step: T - t, total: T, t, x, clean }) === false) return null;
  }
  return x;
}
