/**
 * Main Application Logic
 * Coordinates signal generation, FFT, filtering, and Plotly visualizations.
 */

import { computeFFT, toDB, applyWindow } from './fft.js';
import {
  timeAxis, sine, cosine, square, triangle, sawtooth, chirp,
  whiteNoise, dc, sumSignals, fourierSeriesApprox,
  convolve, crossCorrelation, amSignal, fmSignal,
  dampedSine, gaussianPulse, toCSV, rms
} from './signals.js';
import { idealFilter, butterworth, movingAverage, windowedSincLP, frequencyResponse } from './filters.js';

// ─── State ──────────────────────────────────────────────────────────────────
const state = {
  sampleRate: 1000,
  duration: 1.0,
  components: [],         // array of { type, freq, amp, phase, color }
  signal: null,           // composed signal Float64Array
  fftResult: null,
  filteredSignal: null,
  fourierTerms: 5,
  fourierType: 'square',
  animFrameId: null,
  theme: 'dark',
};

// ─── Plotly layout helpers ───────────────────────────────────────────────────
function plotLayout(title, xLabel, yLabel, extra = {}) {
  const isDark = state.theme === 'dark';
  return {
    title: { text: title, font: { size: 15, color: isDark ? '#e2e8f0' : '#1e293b' } },
    paper_bgcolor: isDark ? '#1a1d2e' : '#ffffff',
    plot_bgcolor:  isDark ? '#0f1117' : '#f8fafc',
    font: { color: isDark ? '#94a3b8' : '#475569', family: 'JetBrains Mono, monospace' },
    xaxis: { title: xLabel, gridcolor: isDark ? '#2d3748' : '#e2e8f0', zerolinecolor: isDark ? '#4a5568' : '#cbd5e1' },
    yaxis: { title: yLabel, gridcolor: isDark ? '#2d3748' : '#e2e8f0', zerolinecolor: isDark ? '#4a5568' : '#cbd5e1' },
    margin: { t: 45, l: 60, r: 20, b: 50 },
    ...extra,
  };
}

function trace(x, y, name, color, mode = 'lines', extra = {}) {
  return { x: Array.from(x), y: Array.from(y), name, mode,
           line: { color, width: 2 }, marker: { color, size: 4 }, ...extra };
}

const COLORS = ['#7c3aed', '#06b6d4', '#f59e0b', '#10b981', '#ef4444', '#ec4899', '#8b5cf6'];

// ─── Signal Studio ──────────────────────────────────────────────────────────
export function addComponent(params) {
  params.id = Date.now();
  params.color = COLORS[state.components.length % COLORS.length];
  state.components.push(params);
  updateStudio();
}

export function removeComponent(id) {
  state.components = state.components.filter(c => c.id !== id);
  updateStudio();
}

export function updateStudio() {
  const fs = state.sampleRate;
  const dur = state.duration;
  const t = timeAxis(fs, dur);

  const signals = state.components.map(c => generateComponent(c, fs, dur));
  state.signal = signals.length > 0 ? sumSignals(signals) : new Float64Array(t.length);

  // Plot individual components + sum
  const traces = signals.map((s, i) => {
    const c = state.components[i];
    return trace(t, s, `${c.type} ${c.freq}Hz`, c.color);
  });

  if (signals.length > 1) {
    traces.push(trace(t, state.signal, 'Sum', '#ffffff', 'lines', { line: { width: 3 } }));
  }

  Plotly.react('plot-signal', traces, plotLayout('Composed Signal', 'Time (s)', 'Amplitude'), { responsive: true });

  // Update stats
  if (state.signal.length > 0) {
    document.getElementById('signal-rms').textContent = rms(state.signal).toFixed(4);
    document.getElementById('signal-peak').textContent = Math.max(...state.signal).toFixed(4);
    document.getElementById('signal-samples').textContent = state.signal.length;
  }
}

function generateComponent(c, fs, dur) {
  switch (c.type) {
    case 'sine':      return sine(c.freq, c.amp, c.phase, fs, dur);
    case 'cosine':    return cosine(c.freq, c.amp, c.phase, fs, dur);
    case 'square':    return square(c.freq, c.amp, c.phase, fs, dur);
    case 'triangle':  return triangle(c.freq, c.amp, c.phase, fs, dur);
    case 'sawtooth':  return sawtooth(c.freq, c.amp, c.phase, fs, dur);
    case 'dc':        return dc(c.amp, fs, dur);
    case 'noise':     return whiteNoise(c.amp, fs, dur);
    case 'chirp':     return chirp(c.freq, c.freq2 || c.freq * 10, c.amp, fs, dur);
    case 'damped':    return dampedSine(c.freq, c.alpha || 2, c.amp, fs, dur);
    case 'am':        return amSignal(c.freq, c.fm || 10, c.amp, c.mod || 0.5, fs, dur);
    case 'fm':        return fmSignal(c.freq, c.fm || 10, c.amp, c.beta || 2, fs, dur);
    case 'gaussian':  return gaussianPulse(c.freq, c.bw || c.freq / 2, c.amp, fs, dur);
    default:          return new Float64Array(Math.floor(fs * dur));
  }
}

// ─── FFT Analyzer ───────────────────────────────────────────────────────────
export function runFFT(opts = {}) {
  if (!state.signal || state.signal.length === 0) {
    alert('Please build a signal first in the Signal Studio tab.'); return;
  }
  const { window = 'hann', scale = 'linear', zeroPad = 1, showPhase = true } = opts;
  state.fftResult = computeFFT(state.signal, state.sampleRate, window, zeroPad);
  const { mag, phase, freqs } = state.fftResult;

  const magData = scale === 'dB' ? toDB(mag) : Array.from(mag);
  const yLabel = scale === 'dB' ? 'Magnitude (dBFS)' : 'Magnitude';

  const traces = [
    { x: Array.from(freqs), y: magData, type: 'bar', name: 'Magnitude',
      marker: { color: '#7c3aed', opacity: 0.85 } },
  ];

  Plotly.react('plot-fft-mag', traces,
    plotLayout(`FFT Magnitude (${window} window)`, 'Frequency (Hz)', yLabel), { responsive: true });

  if (showPhase) {
    const phaseTraces = [trace(freqs, phase.map(p => (p * 180) / Math.PI), 'Phase', '#06b6d4')];
    Plotly.react('plot-fft-phase', phaseTraces,
      plotLayout('FFT Phase', 'Frequency (Hz)', 'Phase (degrees)'), { responsive: true });
  }

  // Peak table
  renderPeakTable(freqs, mag, 10);
  renderFFTStats(mag, freqs);
}

function renderPeakTable(freqs, mag, topN) {
  const pairs = Array.from(mag).map((m, i) => [freqs[i], m]);
  pairs.sort((a, b) => b[1] - a[1]);
  const top = pairs.slice(0, topN);
  const totalPower = Array.from(mag).reduce((s, m) => s + m * m, 0);

  const rows = top.map(([f, m]) =>
    `<tr><td>${f.toFixed(2)}</td><td>${m.toExponential(3)}</td><td>${(20 * Math.log10(m + 1e-12)).toFixed(1)}</td><td>${((m * m / totalPower) * 100).toFixed(1)}%</td></tr>`
  ).join('');
  document.getElementById('fft-peak-table').innerHTML = rows;
}

function renderFFTStats(mag, freqs) {
  const total = Array.from(mag).reduce((s, m) => s + m * m, 0);
  const dc = mag[0];
  document.getElementById('fft-stat-dc').textContent = dc.toFixed(5);
  document.getElementById('fft-stat-power').textContent = total.toFixed(5);
  document.getElementById('fft-stat-freq-res').textContent = (freqs[1] - freqs[0]).toFixed(3) + ' Hz';
  document.getElementById('fft-stat-nyquist').textContent = (state.sampleRate / 2).toFixed(1) + ' Hz';
}

// ─── Fourier Series Lab ──────────────────────────────────────────────────────
export function updateFourierSeries(type, nTerms, freq, amp) {
  state.fourierType = type;
  state.fourierTerms = nTerms;
  const fs = state.sampleRate;
  const dur = state.duration;
  const t = timeAxis(fs, dur);

  // Ideal waveform (many harmonics)
  const ideal = fourierSeriesApprox(type, freq, amp, 200, fs, dur);
  const approx = fourierSeriesApprox(type, freq, amp, nTerms, fs, dur);

  const traces = [
    trace(t, ideal,  `Ideal ${type}`, '#475569', 'lines', { line: { dash: 'dash', width: 1.5 } }),
    trace(t, approx, `Approx (${nTerms} terms)`, '#7c3aed', 'lines'),
  ];

  Plotly.react('plot-fourier',traces, plotLayout(
    `Fourier Series — ${type} wave (N = ${nTerms} terms)`, 'Time (s)', 'Amplitude'), { responsive: true });

  // Gibbs error
  const err = Array.from(ideal).map((v, i) => approx[i] - v);
  const maxErr = Math.max(...err.map(Math.abs));
  document.getElementById('gibbs-error').textContent = (maxErr / amp * 100).toFixed(1) + '%';

  // Spectrum of approximation
  const fftA = computeFFT(approx, fs, 'hann', 1);
  const barTraces = [{ x: Array.from(fftA.freqs), y: Array.from(fftA.mag),
    type: 'bar', name: 'Spectrum', marker: { color: '#06b6d4' } }];
  Plotly.react('plot-fourier-spectrum', barTraces,
    plotLayout('Approximation Spectrum', 'Frequency (Hz)', 'Magnitude',
               { xaxis: { range: [0, freq * (nTerms * 2 + 2)] } }),
    { responsive: true });

  // Formula
  updateFourierFormula(type, nTerms, freq, amp);
}

function updateFourierFormula(type, N, f, A) {
  let formula = '';
  if (type === 'square') {
    const terms = [];
    for (let k = 0; k < N; k++) {
      const n = 2 * k + 1;
      terms.push(`\\frac{1}{${n}}\\sin(${n === 1 ? '' : n + ' \\cdot '}2\\pi ${f}t)`);
    }
    formula = `x(t) = \\frac{4A}{\\pi} \\left[ ${terms.slice(0, 4).join(' + ')}${N > 4 ? ' + \\cdots' : ''} \\right]`;
  } else if (type === 'triangle') {
    formula = `x(t) = \\frac{8A}{\\pi^2} \\sum_{k=0}^{${N - 1}} \\frac{(-1)^k}{(2k+1)^2} \\sin\\left((2k+1) \\cdot 2\\pi ${f}t\\right)`;
  } else if (type === 'sawtooth') {
    formula = `x(t) = \\frac{2A}{\\pi} \\sum_{k=1}^{${N}} \\frac{(-1)^{k+1}}{k} \\sin\\left(k \\cdot 2\\pi ${f}t\\right)`;
  } else if (type === 'halfwave') {
    formula = `x(t) = \\frac{A}{\\pi} + \\frac{A}{2}\\sin(2\\pi ${f}t) + \\frac{2A}{\\pi}\\sum_{k=1}^{${N}} \\frac{(-1)^{k+1}}{4k^2-1}\\cos(2k \\cdot 2\\pi ${f}t)`;
  }
  const el = document.getElementById('fourier-formula');
  if (el) {
    el.textContent = formula;
    if (window.MathJax) MathJax.typesetPromise([el]);
  }
}

// ─── Filter Lab ──────────────────────────────────────────────────────────────
export function runFilter(opts) {
  if (!state.signal || state.signal.length === 0) {
    alert('Build a signal first.'); return;
  }
  const { type, fc, fc2, order, impl } = opts;
  const fs = state.sampleRate;
  const t = timeAxis(fs, state.duration);

  if (impl === 'ideal') {
    state.filteredSignal = idealFilter(state.signal, fs, type, fc, fc2);
  } else if (impl === 'butterworth') {
    state.filteredSignal = butterworth(state.signal, fs, type, fc, order, fc2);
  } else if (impl === 'fir') {
    state.filteredSignal = windowedSincLP(state.signal, fs, fc, 101);
  } else if (impl === 'ma') {
    state.filteredSignal = movingAverage(state.signal, order);
  }

  const traces = [
    trace(t, state.signal, 'Original', '#475569', 'lines', { line: { dash: 'dot', width: 1.5 } }),
    trace(t, state.filteredSignal, 'Filtered', '#7c3aed'),
  ];
  Plotly.react('plot-filter-time', traces, plotLayout('Filter Output — Time Domain', 'Time (s)', 'Amplitude'), { responsive: true });

  // Frequency response
  const { freqs, magDB, phaseDeg } = frequencyResponse(type, fc, fc2, order, fs, impl, 512);
  const freqTraces = [trace(freqs, magDB, 'Magnitude', '#06b6d4')];
  Plotly.react('plot-filter-freq', freqTraces, plotLayout('Filter Frequency Response (Bode)', 'Frequency (Hz)', 'Magnitude (dB)'), { responsive: true });

  // FFT comparison
  const fftOrig   = computeFFT(state.signal, fs, 'hann', 1);
  const fftFilt   = computeFFT(state.filteredSignal, fs, 'hann', 1);
  const specTraces = [
    { x: Array.from(fftOrig.freqs), y: toDB(fftOrig.mag), name: 'Original', type: 'scatter', line: { color: '#475569', dash: 'dot' } },
    { x: Array.from(fftFilt.freqs), y: toDB(fftFilt.mag), name: 'Filtered', type: 'scatter', line: { color: '#7c3aed' } },
  ];
  Plotly.react('plot-filter-spectrum', specTraces, plotLayout('Spectrum Comparison', 'Frequency (Hz)', 'Magnitude (dBFS)'), { responsive: true });
}

// ─── Nyquist / Aliasing Demo ─────────────────────────────────────────────────
export function runNyquistDemo(fSignal, fSampling) {
  const durOriginal = 1.0;
  const fsOrig = 10000; // high-res original
  const tOrig = timeAxis(fsOrig, durOriginal);
  const xOrig = sine(fSignal, 1, 0, fsOrig, durOriginal);

  // Sample at fSampling
  const tSampled = [];
  const xSampled = [];
  for (let i = 0; i < xOrig.length; i += Math.round(fsOrig / fSampling)) {
    tSampled.push(tOrig[i]);
    xSampled.push(xOrig[i]);
  }

  // Reconstruct — simple sinc interpolation alias freq
  const fAlias = Math.abs(fSignal - Math.round(fSignal / fSampling) * fSampling);

  const traces = [
    trace(tOrig, xOrig, `Original ${fSignal} Hz`, '#475569', 'lines', { line: { width: 1.5, dash: 'dot' } }),
    { x: tSampled, y: xSampled, name: 'Sampled points', mode: 'markers',
      marker: { color: '#ef4444', size: 8 } },
  ];

  // If aliasing: show alias
  if (fSignal > fSampling / 2) {
    const xAlias = sine(fAlias, 1, 0, fsOrig, durOriginal);
    traces.push(trace(tOrig, xAlias, `Alias ${fAlias.toFixed(1)} Hz`, '#f59e0b'));
  }

  Plotly.react('plot-nyquist', traces, plotLayout(
    `Nyquist Demo — fs = ${fSampling} Hz, fNyquist = ${fSampling / 2} Hz`,
    'Time (s)', 'Amplitude'), { responsive: true });

  document.getElementById('nyquist-fn').textContent = (fSampling / 2).toFixed(1) + ' Hz';
  document.getElementById('nyquist-alias').textContent =
    fSignal > fSampling / 2 ? `Aliased to ${fAlias.toFixed(1)} Hz` : 'No aliasing';
  document.getElementById('nyquist-status').className =
    fSignal > fSampling / 2 ? 'badge badge-error' : 'badge badge-ok';
  document.getElementById('nyquist-status').textContent =
    fSignal > fSampling / 2 ? 'ALIASING' : 'OK';
}

// ─── Convolution Lab ─────────────────────────────────────────────────────────
export function runConvolution(xType, hType, fs = 200, dur = 0.5) {
  const presets = {
    'rect':    new Float64Array(Math.round(fs * 0.1)).fill(1),
    'sine':    sine(5, 1, 0, fs, dur),
    'gauss':   gaussianPulse(10, 5, 1, fs, dur),
    'impulse': (() => { const a = new Float64Array(Math.round(fs * dur)); a[0] = 1; return a; })(),
    'exp':     (() => { const N = Math.round(fs * dur); const a = new Float64Array(N);
                        for (let i = 0; i < N; i++) a[i] = Math.exp(-5 * i / N); return a; })(),
    'step':    (() => { const N = Math.round(fs * dur); const a = new Float64Array(N); a.fill(1, 0, N/2); return a; })(),
  };

  const x = presets[xType] || presets['rect'];
  const h = presets[hType] || presets['rect'];
  const y = convolve(x, h);

  const Nx = x.length, Nh = h.length, Ny = y.length;
  const tx = timeAxis(fs, Nx / fs);
  const th = timeAxis(fs, Nh / fs);
  const ty = new Float64Array(Ny).map((_, i) => i / fs);

  const traces_x = [trace(tx, x, 'x[n]', '#7c3aed')];
  const traces_h = [trace(th, h, 'h[n]', '#06b6d4')];
  const traces_y = [trace(ty, y, 'y[n] = x★h', '#10b981')];

  Plotly.react('plot-conv-x', traces_x, plotLayout('Input x[n]', 'Time (s)', 'Amplitude'), { responsive: true });
  Plotly.react('plot-conv-h', traces_h, plotLayout('Impulse Response h[n]', 'Time (s)', 'Amplitude'), { responsive: true });
  Plotly.react('plot-conv-y', traces_y, plotLayout('Convolution Output y[n]', 'Time (s)', 'Amplitude'), { responsive: true });
}

// ─── DFT Step-by-step (educational) ─────────────────────────────────────────
export function runDFTStepByStep(N = 16) {
  // Generate simple signal
  const x = Array.from({ length: N }, (_, n) => Math.sin(2 * Math.PI * 2 * n / N) + 0.5 * Math.cos(2 * Math.PI * 5 * n / N));

  // Manual DFT
  const Xre = new Float64Array(N), Xim = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    for (let n = 0; n < N; n++) {
      Xre[k] += x[n] * Math.cos(2 * Math.PI * k * n / N);
      Xim[k] -= x[n] * Math.sin(2 * Math.PI * k * n / N);
    }
  }
  const mag = Array.from(Xre).map((r, i) => Math.sqrt(r * r + Xim[i] * Xim[i]) / N);
  const pha = Array.from(Xre).map((r, i) => (Math.atan2(Xim[i], r) * 180) / Math.PI);

  const ns = Array.from({ length: N }, (_, i) => i);
  Plotly.react('plot-dft-signal', [
    { x: ns, y: x, type: 'bar', name: 'x[n]', marker: { color: '#7c3aed' } }
  ], plotLayout('Input Signal x[n]', 'Sample n', 'Amplitude'), { responsive: true });

  Plotly.react('plot-dft-mag', [
    { x: ns, y: mag, type: 'bar', name: '|X[k]|/N', marker: { color: '#06b6d4' } }
  ], plotLayout('DFT Magnitude |X[k]|/N', 'Frequency bin k', '|X[k]|/N'), { responsive: true });

  Plotly.react('plot-dft-phase', [
    { x: ns, y: pha, type: 'bar', name: '∠X[k]', marker: { color: '#f59e0b' } }
  ], plotLayout('DFT Phase ∠X[k]', 'Frequency bin k', 'Phase (degrees)'), { responsive: true });

  // Fill DFT matrix display
  buildDFTMatrix(N, x, Xre, Xim);
}

function buildDFTMatrix(N, x, Xre, Xim) {
  const el = document.getElementById('dft-formula-display');
  if (!el) return;
  const mag = (k) => Math.sqrt(Xre[k] * Xre[k] + Xim[k] * Xim[k]);
  let rows = '';
  for (let k = 0; k < Math.min(N, 8); k++) {
    rows += `<tr><td>X[${k}]</td><td>${Xre[k].toFixed(3)}</td><td>${Xim[k] >= 0 ? '+' : ''}${Xim[k].toFixed(3)}j</td><td>${(mag(k) / N).toFixed(4)}</td><td>${(Math.atan2(Xim[k], Xre[k]) * 180 / Math.PI).toFixed(1)}°</td></tr>`;
  }
  el.innerHTML = rows;
}

// ─── Export ──────────────────────────────────────────────────────────────────
export function exportSignalCSV() {
  if (!state.signal) return;
  const t = timeAxis(state.sampleRate, state.duration);
  const sigs = [state.signal];
  const labels = ['signal'];
  if (state.filteredSignal) { sigs.push(state.filteredSignal); labels.push('filtered'); }
  const csv = toCSV(t, sigs, labels);
  downloadText(csv, 'signal.csv', 'text/csv');
}

export function exportFFTCSV() {
  if (!state.fftResult) return;
  const { freqs, mag, phase } = state.fftResult;
  const rows = Array.from(freqs).map((f, i) =>
    `${f.toFixed(4)},${mag[i].toExponential(6)},${(phase[i] * 180 / Math.PI).toFixed(3)}`
  );
  downloadText(['freq_hz,magnitude,phase_deg', ...rows].join('\n'), 'fft.csv', 'text/csv');
}

function downloadText(content, filename, mime) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = filename;
  a.click();
}

// ─── Expose to window for HTML event handlers ────────────────────────────────
Object.assign(window, {
  appAddComponent: addComponent,
  appRemoveComponent: removeComponent,
  appUpdateStudio: updateStudio,
  appRunFFT: runFFT,
  appUpdateFourierSeries: updateFourierSeries,
  appRunFilter: runFilter,
  appRunNyquistDemo: runNyquistDemo,
  appRunConvolution: runConvolution,
  appRunDFTStepByStep: runDFTStepByStep,
  appExportSignalCSV: exportSignalCSV,
  appExportFFTCSV: exportFFTCSV,
  appState: state,
});

// Init default signal on load
window.addEventListener('DOMContentLoaded', () => {
  // Default: 50Hz sine + 150Hz sine + noise
  addComponent({ type: 'sine', freq: 50, amp: 1.0, phase: 0 });
  addComponent({ type: 'sine', freq: 150, amp: 0.5, phase: 45 });
  updateStudio();
  runDFTStepByStep(16);
  updateFourierSeries('square', 5, 5, 1);
  runNyquistDemo(100, 300);
  runConvolution('rect', 'exp');
});
