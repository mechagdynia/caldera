"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { createLogParser } = require("../web/logs.js");

const received = [], parse = createLogParser(x => received.push(x));
const frame = 'event: logs\ndata: {"lines":[{"msg":"Привет <script>"}],"next":1}\n\n';
const bytes = new TextEncoder().encode(frame), decoder = new TextDecoder();
for (const byte of bytes) parse(decoder.decode(new Uint8Array([byte]), { stream: true }));
parse(': heartbeat\n\nevent: logs\ndata: {"lines":[],"next":2}\n\n');
assert.equal(received.length, 2);
assert.equal(received[0].lines[0].msg, "Привет <script>");
assert.equal(received[1].next, 2);
assert.throws(() => createLogParser(() => {})("x".repeat(8 * 1024 * 1024 + 1)), /Oversized/);

// Verify app.js append() tolerates empty frames and tracks "err" lines without throwing.
function makeEl(tag = "div") {
  const classes = new Set();
  return {
    tagName: tag.toUpperCase(), children: [], dataset: {}, style: {}, textContent: "", innerHTML: "", title: "", hidden: false,
    scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    get className() { return [...classes].join(" "); },
    set className(v) { classes.clear(); String(v || "").split(/\s+/).filter(Boolean).forEach(c => classes.add(c)); },
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: c => classes.has(c),
      toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
    },
    get childElementCount() { return this.children.length; },
    get firstChild() { return this.children[0] || null; },
    append(...xs) { xs.forEach(x => { x.parentElement = this; this.children.push(x); }); },
    replaceChildren(...xs) { this.children = []; this.append(...xs); },
    remove() { if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(x => x !== this); },
    querySelector(sel) {
      for (const c of this.children) {
        if (sel.startsWith(".") && c.classList.contains(sel.slice(1))) return c;
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }
      return null;
    },
    querySelectorAll() { return []; },
    getBoundingClientRect: () => ({ width: 200, height: 100 }),
    getContext: () => ({ setTransform() {}, clearRect() {}, fillRect() {}, beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, fill() {}, stroke() {}, fillText() {}, measureText: () => ({ width: 10 }) }),
    addEventListener() {}, setAttribute() {}, removeAttribute() {}, hasAttribute: () => false,
  };
}
const els = new Map();
const getEl = sel => { if (!els.has(sel)) els.set(sel, makeEl()); return els.get(sel); };
const ctx = {
  document: { querySelector: getEl, addEventListener() {}, createElement: makeEl, hidden: false },
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "localhost" },
  fetch: () => new Promise(() => {}), ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }),
  requestAnimationFrame() {}, setTimeout() { return 1; }, clearTimeout() {}, performance: { now: () => 0 },
  devicePixelRatio: 1, window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  TextDecoder, createLogParser,
};
// app.js, lock.js and topbar.js (which it needs: the stream, the best-read rule, the bar) run as one script. app.js is a view
// (its code sits between the registration line and the final return); the test runs that code at the top level to reach its functions.
const unwrap = src => src.replace(/^\(globalThis\.BTViews[^\n]*\n/m, "").replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n");
const page = () => ["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "app.js"].map(f => { const src = fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8"); return f === "app.js" ? unwrap(src) : src; }).join("\n");
// app.js resolves UI strings through BTI18N; give the vm the English dictionary.
{
  const enCtx = { window: {} };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../web/i18n-en.js"), "utf8"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;
  ctx.BTI18N = {
    t: (key, params) => {
      let s = en.strings[key] || key;
      if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
      return s;
    },
    stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
    num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
    date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
    tag: "en-US", lang: "en", onChange() {}, apply() {},
  };
}
vm.runInNewContext(page() + `
  clearLog("No log lines yet.");
  append([]);
  append(null);
  globalThis.emptyState = { logCount, warnCount, placeholder: $("#log").children.map(c => c.textContent) };
  append([
    { id: 1, t: 1, src: "srv", lvl: "info", msg: "started" },
    { id: 2, t: 2, src: "eng", lvl: "warn", msg: "fallback" },
    { id: 3, t: 3, src: "eng", lvl: "err", msg: "oom" },
  ]);
  append([]);
  globalThis.loadedState = {
    logCount, warnCount, classes: $("#log").children.map(c => c.className),
    tickerLvl: $("#ticker").dataset.lvl,
  };`, ctx);
assert.deepEqual(JSON.parse(JSON.stringify(ctx.emptyState)), { logCount: 0, warnCount: 0, placeholder: ["No log lines yet."] });
assert.deepEqual(JSON.parse(JSON.stringify(ctx.loadedState)), { logCount: 3, warnCount: 2, classes: ["", "warn", "err"], tickerLvl: "err" });

// Verify app.js tolerates restricted sessionStorage (private mode / sandboxed iframe).
const restrictedCtx = {
  ...ctx,
  sessionStorage: {
    getItem() { throw new Error("SecurityError"); },
    setItem() { throw new Error("SecurityError"); },
  },
};
vm.runInNewContext(page() + `
  setTab("logs");
  globalThis.restrictedTab = tab;`, restrictedCtx);
assert.equal(restrictedCtx.restrictedTab, "logs");

// A dictionary string with markup characters shows escaped wherever it goes into html.
{
  const hostile = { ...ctx, makeEl, BTI18N: { ...ctx.BTI18N, t: key => `<img src=x onerror=${key}>&"`, stateLabel: () => "<b>state</b>" } };
  vm.runInNewContext(page() + `
    drawTotals({ requests: 1, prompt: 2, output: 3, reused: 0, prompt_ms: 0, decode_ms: 0, since: 1 });
    globalThis.hostileTotals = $("#totals").innerHTML;
    globalThis.hostileSession = sessionList({ requests: 1, prompt: 2, output: 3, reused: 0, written: 3, prompt_ms: 1, decode_ms: 1, since: 1 });
    drawReq({ queued: 0, queue: [] }, [], 1);
    globalThis.hostileQueue = $("#p-req").innerHTML;
    $("#tabs").children.push(makeEl());
    $("#tabs").lastElementChild = $("#tabs").children[0];
    drawTabs({ queued: 1 }, [], [], 1, []);
    globalThis.hostileTabs = $("#tabs").innerHTML;`, hostile);
  for (const [name, out] of [["totals", hostile.hostileTotals], ["session", hostile.hostileSession], ["queue", hostile.hostileQueue], ["tabs", hostile.hostileTabs]]) {
    assert.ok(out && !out.includes("<img"), `${name}: dictionary markup reached html unescaped: ${out}`);
    assert.ok(out.includes("&lt;img src=x onerror="), `${name}: dictionary text missing from html`);
  }
}

// Graceful degradation with a single-model / current-backend state payload (no live.models, no loaded_requests,
// minimal model entry without .status, and empty models array).
{
  const singleCtx = { ...ctx };
  vm.runInNewContext(page() + `
    M = {
      live: { state: "idle", slots: { total: 1, active: 0 }, queued: 0 },
      engine: { model: "Mistral-5-Nano", max_context: 32768 },
      models: [{ id: "Mistral-5-Nano" }],
      requests: [],
      slots: [],
      history: {},
      hardware: { gpus: [] },
      hardware_static: { gpus: [] },
      totals: { requests: 0, prompt: 0, output: 0, reused: 0, prompt_ms: 0, decode_ms: 0, since: 1 },
    };
    active = true;
    draw();
    BTBar.update(M);
    BTBar.update({ live: { state: "idle", slots: {} }, engine: { model: "Mistral-5-Nano" }, models: [] });
    globalThis.singleModelOk = true;`, singleCtx);
  assert.equal(singleCtx.singleModelOk, true);
}

// uptime() prefers M.started and falls back to M.totals.since when M.started is absent.
{
  const upCtx = { ...ctx };
  vm.runInNewContext(page() + `
    const realNow = Date.now;
    Date.now = () => 1_700_000_000_000;
    try {
      const nowSec = 1_700_000_000;
      M = { totals: { since: nowSec - 120 } };
      globalThis.upFallback = uptime();
      M = { started: nowSec - 60, totals: { since: nowSec - 3600 } };
      globalThis.upStarted = uptime();
      M = { totals: { since: 0 } };
      globalThis.upNone = uptime();
    } finally {
      Date.now = realNow;
    }`, upCtx);
  assert.equal(upCtx.upFallback, "2 min");
  assert.equal(upCtx.upStarted, "1 min");
  assert.equal(upCtx.upNone, "-");
}

console.log("Log SSE parser and web log handler: passed");
