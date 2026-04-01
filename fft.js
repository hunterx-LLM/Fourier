/**
 * FFT Module — Cooley-Tukey Radix-2 DIT FFT
 * Supports arbitrary-length via zero-padding to next power of 2.
 */

export function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** In-place FFT. re/im are Float64Arrays of length N (must be power of 2). */
export function fftInPlace(re, im) {
  const N = re.length;
  // Bit-reversal permutation
  let j = 0;
  for (let i = 1; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  // Butterfly
  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let curRe = 1, curIm = 0;
      for (let k = 0; k < len / 2; k++) {
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm;
        const vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + len / 2] = uRe - vRe;
        im[i + k + len / 2] = uIm - vIm;
        const newRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = newRe;
      }
    }
  }
}

/** In-place IFFT */
export function ifftInPlace(re, im) {
  const N = re.length;
  // Conjugate
  for (let i = 0; i < N; i++) im[i] = -im[i];
  fftInPlace(re, im);
  // Conjugate and scale
  for (let i = 0; i < N; i++) {
    re[i] /= N;
    im[i] = -im[i] / N;
  }
}

/**
 * Compute FFT of real signal `x`.
 * Returns { re, im, mag, phase, freqs, N }
 * @param {number[]} x  - input samples
 * @param {number} fs   - sample rate (Hz)
 * @param {string} window - 'rect'|'hann'|'hamming'|'blackman'|'flattop'
 * @param {number} zeroPadFactor - 1,2,4 for zero padding
 */
export function computeFFT(x, fs, window = 'hann', zeroPadFactor = 1) {
  const xLen = x.length;
  const N = nextPow2(xLen * zeroPadFactor);
  const w = applyWindow(window, xLen);

  const re = new Float64Array(N);
  const im = new Float64Array(N);

  // Apply window and copy
  for (let i = 0; i < xLen; i++) {
    re[i] = x[i] * w[i];
  }

  fftInPlace(re, im);

  // One-sided spectrum (N/2 + 1 bins)
  const half = N / 2 + 1;
  const mag = new Float64Array(half);
  const pha = new Float64Array(half);
  const freqs = new Float64Array(half);

  for (let i = 0; i < half; i++) {
    // Scale: divide by N, multiply by 2 for one-sided (except DC and Nyquist)
    const scale = (i === 0 || i === N / 2) ? 1 / N : 2 / N;
    mag[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]) * scale;
    pha[i] = Math.atan2(im[i], re[i]);
    freqs[i] = (i * fs) / N;
  }

  return { re, im, mag, phase: pha, freqs, N, xLen };
}

/** Window function factory */
export function applyWindow(type, N) {
  const w = new Float64Array(N);
  switch (type) {
    case 'hann':
      for (let n = 0; n < N; n++) w[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / (N - 1)));
      break;
    case 'hamming':
      for (let n = 0; n < N; n++) w[n] = 0.54 - 0.46 * Math.cos((2 * Math.PI * n) / (N - 1));
      break;
    case 'blackman':
      for (let n = 0; n < N; n++)
        w[n] = 0.42 - 0.5 * Math.cos((2 * Math.PI * n) / (N - 1)) + 0.08 * Math.cos((4 * Math.PI * n) / (N - 1));
      break;
    case 'flattop':
      for (let n = 0; n < N; n++)
        w[n] = 1 - 1.93 * Math.cos((2 * Math.PI * n) / (N - 1))
             + 1.29 * Math.cos((4 * Math.PI * n) / (N - 1))
             - 0.388 * Math.cos((6 * Math.PI * n) / (N - 1))
             + 0.032 * Math.cos((8 * Math.PI * n) / (N - 1));
      break;
    default: // rect
      w.fill(1);
  }
  return w;
}

/** Convert magnitude to dBFS */
export function toDB(mag) {
  return Array.from(mag).map(v => 20 * Math.log10(Math.max(v, 1e-12)));
}

/** Compute DFT manually (for small N, educational, shows formula) */
export function computeDFT(x) {
  const N = x.length;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    for (let n = 0; n < N; n++) {
      const angle = (2 * Math.PI * k * n) / N;
      re[k] += x[n] * Math.cos(angle);
      im[k] -= x[n] * Math.sin(angle);
    }
  }
  return { re, im };
}
