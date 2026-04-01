/**
 * Signal Generation Module
 * All generators return Float64Array of samples.
 */

export const SAMPLE_RATE = 1000; // Hz default
export const DURATION    = 1.0;  // seconds default

/** Generate time axis */
export function timeAxis(sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const t = new Float64Array(N);
  for (let i = 0; i < N; i++) t[i] = i / sampleRate;
  return t;
}

/** Sinusoid: A * cos(2π f t + φ) */
export function sine(freq, amp, phaseDeg, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const phi = (phaseDeg * Math.PI) / 180;
  for (let i = 0; i < N; i++) s[i] = amp * Math.sin(2 * Math.PI * freq * (i / sampleRate) + phi);
  return s;
}

export function cosine(freq, amp, phaseDeg, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const phi = (phaseDeg * Math.PI) / 180;
  for (let i = 0; i < N; i++) s[i] = amp * Math.cos(2 * Math.PI * freq * (i / sampleRate) + phi);
  return s;
}

/** Square wave via Fourier series (100 harmonics for accuracy) */
export function square(freq, amp, phaseDeg, sampleRate, duration, harmonics = 100) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const phi = (phaseDeg * Math.PI) / 180;
  for (let k = 1; k <= harmonics; k += 2) {
    const a = (4 * amp) / (Math.PI * k);
    for (let i = 0; i < N; i++)
      s[i] += a * Math.sin(2 * Math.PI * freq * k * (i / sampleRate) + phi);
  }
  return s;
}

/** Triangle wave via Fourier series */
export function triangle(freq, amp, phaseDeg, sampleRate, duration, harmonics = 50) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const phi = (phaseDeg * Math.PI) / 180;
  for (let k = 0; k < harmonics; k++) {
    const n = 2 * k + 1;
    const a = (8 * amp) / (Math.PI * Math.PI * n * n) * (k % 2 === 0 ? 1 : -1);
    for (let i = 0; i < N; i++)
      s[i] += a * Math.sin(2 * Math.PI * freq * n * (i / sampleRate) + phi);
  }
  return s;
}

/** Sawtooth wave via Fourier series */
export function sawtooth(freq, amp, phaseDeg, sampleRate, duration, harmonics = 50) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const phi = (phaseDeg * Math.PI) / 180;
  for (let k = 1; k <= harmonics; k++) {
    const a = (2 * amp) / (Math.PI * k) * (k % 2 === 0 ? -1 : 1);
    for (let i = 0; i < N; i++)
      s[i] += a * Math.sin(2 * Math.PI * freq * k * (i / sampleRate) + phi);
  }
  return s;
}

/** Chirp (linear sweep) */
export function chirp(f0, f1, amp, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const k = (f1 - f0) / duration;
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate;
    s[i] = amp * Math.sin(2 * Math.PI * (f0 * t + 0.5 * k * t * t));
  }
  return s;
}

/** AM modulated signal */
export function amSignal(fc, fm, amp, modIndex, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate;
    s[i] = amp * (1 + modIndex * Math.sin(2 * Math.PI * fm * t)) * Math.cos(2 * Math.PI * fc * t);
  }
  return s;
}

/** FM modulated signal */
export function fmSignal(fc, fm, amp, betaIndex, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate;
    s[i] = amp * Math.sin(2 * Math.PI * fc * t + betaIndex * Math.sin(2 * Math.PI * fm * t));
  }
  return s;
}

/** Gaussian pulse */
export function gaussianPulse(fc, bw, amp, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  const t0 = duration / 2;
  const sigma = 1 / (Math.PI * bw);
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate - t0;
    s[i] = amp * Math.exp(-(t * t) / (2 * sigma * sigma)) * Math.cos(2 * Math.PI * fc * t);
  }
  return s;
}

/** Damped sinusoid: A * exp(-alpha*t) * sin(2π f t) */
export function dampedSine(freq, alpha, amp, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate;
    s[i] = amp * Math.exp(-alpha * t) * Math.sin(2 * Math.PI * freq * t);
  }
  return s;
}

/** DC signal */
export function dc(value, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  return new Float64Array(N).fill(value);
}

/** White Gaussian noise */
export function whiteNoise(amp, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  // Box-Muller transform
  for (let i = 0; i < N; i += 2) {
    const u1 = Math.random(), u2 = Math.random();
    const r = Math.sqrt(-2 * Math.log(u1 + 1e-12));
    s[i] = amp * r * Math.cos(2 * Math.PI * u2);
    if (i + 1 < N) s[i + 1] = amp * r * Math.sin(2 * Math.PI * u2);
  }
  return s;
}

/** Sum array of signals (must have same length) */
export function sumSignals(signals) {
  if (signals.length === 0) return new Float64Array(0);
  const N = signals[0].length;
  const out = new Float64Array(N);
  for (const s of signals) for (let i = 0; i < N; i++) out[i] += s[i];
  return out;
}

/** RMS value */
export function rms(x) {
  return Math.sqrt(x.reduce((acc, v) => acc + v * v, 0) / x.length);
}

/** SNR in dB */
export function snr(signal, noise) {
  const ps = rms(signal) ** 2;
  const pn = rms(noise) ** 2;
  return 10 * Math.log10(ps / (pn + 1e-12));
}

/** Fourier series approximation with N harmonics for common waveforms */
export function fourierSeriesApprox(type, freq, amp, nTerms, sampleRate, duration) {
  const N = Math.floor(sampleRate * duration);
  const s = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / sampleRate;
    if (type === 'square') {
      for (let k = 1; k <= 2 * nTerms - 1; k += 2) {
        s[i] += (4 * amp / (Math.PI * k)) * Math.sin(2 * Math.PI * freq * k * t);
      }
    } else if (type === 'triangle') {
      for (let k = 0; k < nTerms; k++) {
        const n = 2 * k + 1;
        s[i] += (8 * amp / (Math.PI * Math.PI * n * n)) * (k % 2 === 0 ? 1 : -1) * Math.sin(2 * Math.PI * freq * n * t);
      }
    } else if (type === 'sawtooth') {
      for (let k = 1; k <= nTerms; k++) {
        s[i] += (2 * amp / (Math.PI * k)) * (k % 2 === 0 ? -1 : 1) * Math.sin(2 * Math.PI * freq * k * t);
      }
    } else if (type === 'halfwave') {
      // Half-wave rectified sine
      s[i] += amp / Math.PI;
      s[i] += (amp / 2) * Math.sin(2 * Math.PI * freq * t);
      for (let k = 1; k <= nTerms; k++) {
        const m = 2 * k;
        const coeff = (2 * amp / Math.PI) * (Math.pow(-1, k + 1)) / (m * m - 1);
        s[i] += coeff * Math.cos(2 * Math.PI * freq * m * t);
      }
    }
  }
  return s;
}

/** Compute linear convolution of x and h */
export function convolve(x, h) {
  const Lx = x.length, Lh = h.length;
  const Ly = Lx + Lh - 1;
  const y = new Float64Array(Ly);
  for (let n = 0; n < Ly; n++) {
    for (let k = 0; k < Lh; k++) {
      if (n - k >= 0 && n - k < Lx) y[n] += x[n - k] * h[k];
    }
  }
  return y;
}

/** Compute cross-correlation of x and y */
export function crossCorrelation(x, y) {
  const N = x.length + y.length - 1;
  const r = new Float64Array(N);
  const offset = y.length - 1;
  for (let lag = -(y.length - 1); lag < x.length; lag++) {
    let sum = 0;
    for (let n = 0; n < y.length; n++) {
      if (lag + n >= 0 && lag + n < x.length) sum += x[lag + n] * y[n];
    }
    r[lag + offset] = sum;
  }
  return r;
}

/** Export signal to CSV string */
export function toCSV(t, signals, labels) {
  const header = ['time', ...labels].join(',');
  const rows = t.map((ti, i) => {
    const vals = signals.map(s => s[i].toFixed(8));
    return [ti.toFixed(8), ...vals].join(',');
  });
  return [header, ...rows].join('\n');
}
