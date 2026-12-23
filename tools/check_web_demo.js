#!/usr/bin/env node
// Check that the JavaScript port in docs/index.html reproduces the Python
// features and class probabilities on the reference frames written by
// tools/export_web_model.py. Usage: node tools/check_web_demo.js
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'docs', 'index.html'), 'utf8');
const m = html.match(/<script id="amc-core">([\s\S]*?)<\/script>/);
if (!m) { console.error('amc-core script not found'); process.exit(2); }
const ctx = { console, Math, Float64Array, Array, JSON };
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(m[1], ctx);
const A = ctx.AMC;
const ref = JSON.parse(fs.readFileSync(path.join(root, 'docs', 'reference_frames.json'), 'utf8'));

let maxFeatRel = 0, maxProbAbs = 0, argmaxAgree = 0;
for (const fr of ref.frames) {
  const out = A.extractFeatures(Float64Array.from(fr.re), Float64Array.from(fr.im));
  out.features.forEach((v, i) => {
    const r = fr.features[i];
    maxFeatRel = Math.max(maxFeatRel, Math.abs(v - r) / Math.max(1e-3, Math.abs(r)));
  });
  const p = A.predict(out.features);
  p.forEach((v, i) => { maxProbAbs = Math.max(maxProbAbs, Math.abs(v - fr.probs[i])); });
  if (p.indexOf(Math.max(...p)) === fr.probs.indexOf(Math.max(...fr.probs))) argmaxAgree++;
}

// sanity check of the JS generator + classifier: noise-free-ish frames should mostly be classified correctly
let correct = 0, total = 0;
for (const mod of A.CLASSES) for (let k = 0; k < 10; k++) {
  const s = A.generate(mod, 20, { phase: true, cfo: true, phaseNoise: true, timing: true, multipath: false }, 1000 + k * 7 + mod.length);
  const p = A.predict(A.extractFeatures(s.re, s.im).features);
  if (A.CLASSES[p.indexOf(Math.max(...p))] === mod) correct++;
  total++;
}

const res = { frames: ref.frames.length, max_feature_rel_err: maxFeatRel, max_prob_abs_err: maxProbAbs,
  argmax_agree: argmaxAgree, js_generator_acc_at_20dB: correct / total };
console.log(JSON.stringify(res));
const ok = maxFeatRel < 1e-6 && maxProbAbs < 1e-6 && argmaxAgree === ref.frames.length && correct / total >= 0.85;
process.exit(ok ? 0 : 1);
