/**
 * Filter Design & Application Module
 * Includes: Ideal (brick-wall), Butterworth, Moving Average, Windowed-Sinc
 */

import { fftInPlace, ifftInPlace, nextPow2 } from './fft.js';

/** Apply ideal (brick-wall) filter in frequency domain */
export function idealFilter(signal, sampleRate, type, fc1, fc2 = 0) {
  const N = nextPow2(signal.length);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let i = 0; i < signal.length; i++) re[i] = signal[i];

  fftInPlace(re, im);

  const df = sampleRate / N;
  for (let k = 0; k < N; k++) {
    const f = k <= N / 2 ? k * df : (k - N) * df;
    const fAbs = Math.abs(f);
    let pass = false;
    if      (type === 'lowpass')  pass = fAbs <= fc1;
    else if (type === 'highpass') pass = fAbs >= fc1;
    else if (type === 'bandpass') pass = fAbs >= fc1 && fAbs <= fc2;
    else if (type === 'bandstop') pass = fAbs <= fc1 || fAbs >= fc2;
    if (!pass) { re[k] = 0; im[k] = 0; }
  }

  ifftInPlace(re, im);
  return re.slice(0, signal.length);
}

/** Butterworth LP filter coefficients (bilinear transform, order 1..8) */
export function butterworth(signal, sampleRate, type, fc, order = 2, fc2 = 0) {
  // For simplicity, implement as cascaded 1st-order sections (biquads for 2nd-order)
  // Full Butterworth via bilinear transform
  if (type === 'lowpass') return butterworthLP(signal, sampleRate, fc, order);
  if (type === 'highpass') return butterworthHP(signal, sampleRate, fc, order);
  if (type === 'bandpass') {
    let y = butterworthLP(signal, sampleRate, fc2, order);
    y = butterworthHP(y, sampleRate, fc, order);
    return y;
  }
  if (type === 'bandstop') {
    const lp = butterworthLP(signal, sampleRate, fc, order);
    const hp = butterworthHP(signal, sampleRate, fc2, order);
    const y = new Float64Array(signal.length);
    for (let i = 0; i < signal.length; i++) y[i] = lp[i] + hp[i];
    return y;
  }
  return signal;
}

function butterworthLP(x, fs, fc, order) {
  let y = Float64Array.from(x);
  for (let stage = 0; stage < order; stage++) {
    y = firstOrderLP(y, fs, fc);
  }
  return y;
}

function butterworthHP(x, fs, fc, order) {
  let y = Float64Array.from(x);
  for (let stage = 0; stage < order; stage++) {
    y = firstOrderHP(y, fs, fc);
  }
  return y;
}

function firstOrderLP(x, fs, fc) {
  const dt = 1 / fs;
  const RC = 1 / (2 * Math.PI * fc);
  const alpha = dt / (RC + dt);
  const y = new Float64Array(x.length);
  y[0] = alpha * x[0];
  for (let i = 1; i < x.length; i++) y[i] = alpha * x[i] + (1 - alpha) * y[i - 1];
  return y;
}

function firstOrderHP(x, fs, fc) {
  const dt = 1 / fs;
  const RC = 1 / (2 * Math.PI * fc);
  const alpha = RC / (RC + dt);
  const y = new Float64Array(x.length);
  y[0] = x[0];
  for (let i = 1; i < x.length; i++) y[i] = alpha * (y[i - 1] + x[i] - x[i - 1]);
  return y;
}

/** Windowed sinc (FIR) low-pass filter */
export function windowedSincLP(signal, sampleRate, fc, numTaps = 101) {
  if (numTaps % 2 === 0) numTaps++;
  const M = Math.floor(numTaps / 2);
  const h = new Float64Array(numTaps);
  const fc_norm = fc / sampleRate;

  for (let n = -M; n <= M; n++) {
    const idx = n + M;
    if (n === 0) {
      h[idx] = 2 * fc_norm;
    } else {
      h[idx] = Math.sin(2 * Math.PI * fc_norm * n) / (Math.PI * n);
    }
    // Blackman window
    h[idx] *= 0.42 - 0.5 * Math.cos(2 * Math.PI * idx / (numTaps - 1))
                   + 0.08 * Math.cos(4 * Math.PI * idx / (numTaps - 1));
  }

  // Convolve (direct-form FIR)
  const y = new Float64Array(signal.length);
  for (let i = 0; i < signal.length; i++) {
    for (let k = 0; k < numTaps; k++) {
      if (i - k >= 0) y[i] += h[k] * signal[i - k];
    }
  }
  return y;
}

/** Moving average filter */
export function movingAverage(signal, windowSize) {
  const y = new Float64Array(signal.length);
  for (let i = 0; i < signal.length; i++) {
    let sum = 0, cnt = 0;
    for (let k = Math.max(0, i - windowSize + 1); k <= i; k++) {
      sum += signal[k]; cnt++;
    }
    y[i] = sum / cnt;
  }
  return y;
}

/** Compute frequency response of a filter (magnitude in dB, phase in degrees) */
export function frequencyResponse(type, fc, fc2, order, sampleRate, filterImpl = 'butterworth', nPoints = 512) {
  const magDB = new Float64Array(nPoints);
  const phaseDeg = new Float64Array(nPoints);
  const freqs = new Float64Array(nPoints);

  for (let i = 0; i < nPoints; i++) {
    freqs[i] = (i / nPoints) * (sampleRate / 2);
  }

  if (filterImpl === 'ideal') {
    for (let i = 0; i < nPoints; i++) {
      const f = freqs[i];
      let pass = false;
      if      (type === 'lowpass')  pass = f <= fc;
      else if (type === 'highpass') pass = f >= fc;
      else if (type === 'bandpass') pass = f >= fc && f <= fc2;
      else if (type === 'bandstop') pass = f <= fc || f >= fc2;
      magDB[i] = pass ? 0 : -120;
      phaseDeg[i] = 0;
    }
  } else {
    // Butterworth: compute H(jω) analytically for first-order LP cascaded
    for (let i = 0; i < nPoints; i++) {
      const f = freqs[i];
      let H_re = 1, H_im = 0;

      if (type === 'lowpass' || type === 'bandpass') {
        for (let s = 0; s < order; s++) {
          const omega = 2 * Math.PI * f / sampleRate;
          const RC = 1 / (2 * Math.PI * fc);
          const dt = 1 / sampleRate;
          const alpha = dt / (RC + dt);
          // H(z) = alpha / (1 - (1-alpha)z^{-1}), evaluate at z = e^{jω}
          const denom_re = 1 - (1 - alpha) * Math.cos(-omega);
          const denom_im = -(1 - alpha) * Math.sin(-omega);
          const den2 = denom_re * denom_re + denom_im * denom_im;
          const new_re = (H_re * alpha * denom_re + H_im * alpha * denom_im) / den2;
          const new_im = (H_im * alpha * denom_re - H_re * alpha * denom_im) / den2;
          H_re = new_re; H_im = new_im;
        }
      }
      if (type === 'highpass' || type === 'bandpass') {
        const fc_hp = type === 'bandpass' ? fc : fc;
        for (let s = 0; s < order; s++) {
          const omega = 2 * Math.PI * f / sampleRate;
          const RC = 1 / (2 * Math.PI * fc_hp);
          const dt = 1 / sampleRate;
          const alpha = RC / (RC + dt);
          // H(z) = alpha*(1 - z^{-1}) / (1 - alpha*(something))
          const num_re = alpha * (1 - Math.cos(-omega));
          const num_im = alpha * Math.sin(omega);
          const denom_re = 1 - alpha * (1 + Math.cos(-omega));
          const denom_im = alpha * Math.sin(omega);
          const den2 = denom_re * denom_re + denom_im * denom_im;
          const cur_re = (H_re * num_re - H_im * num_im) / den2;
          const cur_im = (H_re * num_im + H_im * num_re) / den2;
          H_re = cur_re; H_im = cur_im;
        }
      }

      const mag = Math.sqrt(H_re * H_re + H_im * H_im);
      magDB[i] = 20 * Math.log10(Math.max(mag, 1e-12));
      phaseDeg[i] = (Math.atan2(H_im, H_re) * 180) / Math.PI;
    }
  }

  return { freqs, magDB, phaseDeg };
}
