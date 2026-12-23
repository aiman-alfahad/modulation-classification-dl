// Smoke-test the UI script of docs/index.html in Node with a minimal fake DOM
// (no browser available): catches runtime errors in event handlers and drawing code.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');
const html = fs.readFileSync(path.join(__dirname, '..', 'docs', 'index.html'), 'utf8');
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const ctx2d = new Proxy({}, { get: (t, k) => (k in t ? t[k] : () => {}), set: (t, k, v) => { t[k] = v; return true; } });
const els = {}, handlers = {};
function el(id) {
  if (!els[id]) {
    const isCanvas = ['const', 'iq', 'acc'].includes(id);
    els[id] = { id, value: id === 'snr' ? '10' : '', checked: ['phase', 'cfo', 'pn', 'timing'].includes(id), innerHTML: '', textContent: '',
      width: isCanvas ? 420 : 0, height: isCanvas ? 380 : 0, clientWidth: 400, style: {},
      getContext: () => ctx2d, appendChild: () => {},
      addEventListener: (ev, fn) => { (handlers[id + ':' + ev] = handlers[id + ':' + ev] || []).push(fn); } };
  }
  return els[id];
}
const window = { devicePixelRatio: 2, addEventListener: () => {} };
const document = { getElementById: el, createElement: () => ({}), documentElement: {} };
const sandbox = { window, document, getComputedStyle: () => ({ getPropertyValue: () => ' #123456' }), Math, Float64Array, Array, JSON, console };
sandbox.globalThis = sandbox.window;
vm.createContext(sandbox);
for (const s of scripts) vm.runInContext(s, sandbox);
for (const mod of window.AMC.CLASSES) {
  el('mod').value = mod; el('mp').checked = mod === 'GFSK';
  for (const fn of handlers['gen:click']) fn();
  if (!/Prediction: <b>/.test(el('verdict').innerHTML)) throw new Error('no verdict for ' + mod);
}
for (const fn of handlers['snr:input']) fn();
console.log('UI smoke test OK; last verdict:', el('verdict').innerHTML.replace(/<[^>]+>/g, ''));
