/* OCR worker: text detection (PP-OCRv6 tiny) -> line building -> recognition (PP-OCRv6 small). */
'use strict';
importScripts('ort.js');
const url = f => new URL(f, self.location.href).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = { mjs: url('ort-wasm.js'), wasm: url('ort-wasm.wasm') };

const DET_AREA = 1.1e6;     // detector input is shrunk to at most this many pixels
const PAD = 16;             // border around the picture, so text at the edge is found
const MIN_CONF = 0.6;
let det, rec, chars, loading;

async function get(f) {
  const r = await fetch(url(f));
  if (!r.ok) throw new Error(f + ': HTTP ' + r.status);
  return r;
}
async function load() {
  const [d, r, t] = await Promise.all([
    get('det.onnx').then(r => r.arrayBuffer()), get('rec.onnx').then(r => r.arrayBuffer()), get('dict.txt').then(r => r.text())]);
  const o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  det = await ort.InferenceSession.create(d, o);
  rec = await ort.InferenceSession.create(r, o);
  chars = [''].concat(t.replace(/\n$/, '').split('\n'), [' ']);
}

function canvas(w, h) {
  const g = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  return g;
}
function tensor(px, w, h, mean, std) {          // RGBA -> planar BGR
  const n = w * h, f = new Float32Array(n * 3);
  for (let c = 0; c < 3; c++) {
    const k = 1 / (255 * std[c]), m = mean[c] / std[c], o = c * n;
    for (let i = 0, p = 2 - c; i < n; i++, p += 4) f[o + i] = px[p] * k - m;
  }
  return new ort.Tensor('float32', f, [1, 3, h, w]);
}

async function detect(src, w, h) {
  const s = Math.min(1, Math.sqrt(DET_AREA / (w * h)));
  const dw = Math.round(w * s), dh = Math.round(h * s);
  const W = Math.ceil((dw + 2 * PAD) / 32) * 32, H = Math.ceil((dh + 2 * PAD) / 32) * 32;
  const g = canvas(W, H);
  g.drawImage(src, 0, 0, w, h, 0, 0, W, H);     // edge colour is close enough for the border
  g.drawImage(src, 0, 0, w, h, PAD, PAD, dw, dh);
  const x = tensor(g.getImageData(0, 0, W, H).data, W, H, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
  const out = await det.run({ [det.inputNames[0]]: x });
  const p = out[det.outputNames[0]].data;
  // connected components of the text map
  const TH = 0.5, seen = new Uint8Array(W * H), stack = [], res = [];
  for (let i0 = 0; i0 < W * H; i0++) {
    if (seen[i0] || p[i0] <= TH) continue;
    let x0 = W, x1 = 0, y0 = H, y1 = 0, area = 0, sum = 0;
    seen[i0] = 1; stack.push(i0);
    while (stack.length) {
      const i = stack.pop(), cx = i % W, cy = (i - cx) / W;
      area++; sum += p[i];
      if (cx < x0) x0 = cx; if (cx > x1) x1 = cx; if (cy < y0) y0 = cy; if (cy > y1) y1 = cy;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = cx + dx, ny = cy + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const j = ny * W + nx;
        if (!seen[j] && p[j] > TH) { seen[j] = 1; stack.push(j); }
      }
    }
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    if (bw < 3 || bh < 3 || sum / area < 0.6) continue;
    const e = area * 1.8 / (2 * (bw + bh));     // the map marks shrunken text: grow it back
    const X0 = Math.max(0, (x0 - e - PAD) / s), Y0 = Math.max(0, (y0 - e - PAD) / s);
    const X1 = Math.min(w, (x1 + 1 + e - PAD) / s), Y1 = Math.min(h, (y1 + 1 + e - PAD) / s);
    if (X1 - X0 > 6 && Y1 - Y0 > 6) res.push([X0, Y0, X1, Y1]);
  }
  return res;
}

const mid = b => (b[1] + b[3]) / 2, tall = b => b[3] - b[1];
/* Is the picture between two pieces of one row plain bubble colour? */
function plain(px, w, a, b) {
  const y0 = Math.max(a[1], b[1]) + tall(a) * 0.25 | 0, y1 = Math.min(a[3], b[3]) - tall(a) * 0.2 | 0;
  const x0 = a[2] | 0, x1 = b[0] | 0;
  if (x1 <= x0) return true;
  let lo = [255, 255, 255], hi = [0, 0, 0];
  for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) for (let c = 0; c < 3; c++) {
    const v = px[(y * w + x) * 4 + c];
    if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v;
  }
  return Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) < 60;
}
function join(px, w, boxes) {
  boxes.sort((a, b) => a[0] - b[0]);
  for (let again = true; again;) {
    again = false;
    outer: for (let i = 0; i < boxes.length; i++) for (let j = 0; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      if (i === j || a[0] > b[0]) continue;
      const H = Math.max(tall(a), tall(b)), h = Math.min(tall(a), tall(b));
      const over = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
      if (h < H * 0.7 || over < h * 0.6 || b[0] - a[2] > H * 1.3 || !plain(px, w, a, b)) continue;
      boxes[i] = [a[0], Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])];
      boxes.splice(j, 1);
      again = true; break outer;
    }
  }
  return boxes;
}

/* Which pixels of a box differ from its most common colour (the bubble)? */
function inkOf(px, w, b) {
  const x0 = Math.floor(b[0]), y0 = Math.floor(b[1]), W = Math.min(w, Math.ceil(b[2])) - x0, H = Math.ceil(b[3]) - y0;
  const count = new Map();
  let best = 0, key = 0;
  for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) {
    const i = ((y + y0) * w + x + x0) * 4, k = (px[i] >> 4) << 8 | (px[i + 1] >> 4) << 4 | px[i + 2] >> 4;
    const n = (count.get(k) || 0) + 1;
    count.set(k, n);
    if (n > best) { best = n; key = k; }
  }
  const bg = [(key >> 8) * 16 + 8, (key >> 4 & 15) * 16 + 8, (key & 15) * 16 + 8], ink = new Uint8Array(W * H);
  let n = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = ((y + y0) * w + x + x0) * 4;
    if (Math.max(Math.abs(px[i] - bg[0]), Math.abs(px[i + 1] - bg[1]), Math.abs(px[i + 2] - bg[2])) > 48) { ink[y * W + x] = 1; n++; }
  }
  return { ink, x0, y0, W, H, clear: n < W * H * 0.6 };
}
/* Cut off kana that the detector glued to the top (own furigana) or bottom (next line's furigana). */
function trim(px, w, b) {
  const { ink, y0, W, H, clear } = inkOf(px, w, b);
  if (!clear) return b;
  const row = new Float32Array(H);
  for (let y = 0; y < H; y++) { let n = 0; for (let x = 0; x < W; x++) n += ink[y * W + x]; row[y] = n; }
  const quiet = Math.max(...row) * 0.04, runs = [];
  for (let y = 0, s = -1; y <= H; y++) {
    const on = y < H && row[y] > quiet;
    if (on && s < 0) s = y;
    if (!on && s >= 0) { runs.push([s, y]); s = -1; }
  }
  if (runs.length < 2) return b;
  const main = runs.reduce((a, r) => r[1] - r[0] > a[1] - a[0] ? r : a), M = main[1] - main[0];
  if (M < 16) return b;
  const out = b.slice(), small = r => r[1] - r[0] >= M * 0.3 && r[1] - r[0] <= M * 0.75;
  for (const r of runs) {
    if (r[1] <= main[0] && small(r)) out[1] = Math.max(out[1], y0 + (r[1] + main[0]) / 2);
    if (r[0] >= main[1] && small(r)) out[3] = Math.min(out[3], y0 + (r[0] + main[1]) / 2);
  }
  return out;
}
/* Split a row at bubble edges (separate lines) and at wide phrase gaps (pieces of one line). */
function pieces(px, w, b) {
  const { ink, x0, W, H, clear } = inkOf(px, w, b);
  if (!clear) return [[b]];
  const lines = [[]];
  let from = 0, last = -1, wall = 0, any = false;
  const cut = (to) => { if (any) lines[lines.length - 1].push([Math.max(b[0], x0 + from), b[1], Math.min(b[2], x0 + to), b[3]]); any = false; };
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) n += ink[y * W + x];
    if (n >= H * 0.97) {
      if (++wall === 3) { cut(x - 2); if (lines[lines.length - 1].length) lines.push([]); }
      if (wall >= 3) { from = x + 1; last = x; }
      continue;
    }
    wall = 0;
    if (n > 1) {
      if (any && x - last > H * 0.7) { const m = (x + last) / 2; cut(m); from = m; }
      any = true; last = x;
    }
  }
  cut(W);
  return lines.filter(l => l.length);
}

async function recognise(src, b) {
  const w = b[2] - b[0], h = b[3] - b[1];
  const W = Math.max(48, Math.ceil(48 * w / h));
  const g = canvas(W, 48);
  g.drawImage(src, b[0], b[1], w, h, 0, 0, W, 48);
  const x = tensor(g.getImageData(0, 0, W, 48).data, W, 48, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
  const out = (await rec.run({ [rec.inputNames[0]]: x }))[rec.outputNames[0]];
  const [, T, C] = out.dims, p = out.data;
  let text = '', sum = 0, n = 0, last = 0;
  for (let t = 0; t < T; t++) {
    let k = 0, v = -1;
    for (let c = 0, o = t * C; c < C; c++) if (p[o + c] > v) { v = p[o + c]; k = c; }
    if (k && k !== last) { text += chars[k] || ''; sum += v; n++; }
    last = k;
  }
  return { text, conf: n ? sum / n : 0 };
}
/* The game puts wide gaps between phrases: keep spaces only between ASCII words. */
const tidy = s => fix(s.replace(/\u3000/g, ' ').replace(/([^\x00-\x7f]) +/g, '$1').replace(/ +([^\x00-\x7f])/g, '$1').trim());
/* Shapes that are the same in rounded fonts: pick the one Japanese would use. */
const LOOK = { '夕': 'タ', '力': 'カ', '口': 'ロ', '二': 'ニ', '八': 'ハ', '工': 'エ', '一': 'ー', 'へ': 'ヘ' };
const fix = s => s.replace(/儿/g, 'ル').replace(/卜/g, 'ト')
  .replace(/べ(?=[ァ-ヶー])/g, 'ベ').replace(/ぺ(?=[ァ-ヶー])/g, 'ペ').replace(/へ(?=ルメット|ルプ|ッド|リコプター)/g, 'ヘ')
  .replace(/(?<=[ァ-ヶー])[夕力口二八工一へ](?=[ァ-ヶー])/g, c => LOOK[c]).replace(/\b([AP]M)(?=\d)/g, '$1 ');

/* Tiny kana sitting right on top of a taller line. */
function isRuby(l, all) {
  if (!/^[\u3041-\u309f\u30a0-\u30ff\s、。・,.]+$/.test(l.text)) return false;
  return all.some(m => m !== l && tall(l.b) < tall(m.b) * 0.8 && mid(l.b) < m.b[1] + tall(m.b) * 0.2 &&
    m.b[1] - l.b[3] < tall(l.b) * 0.6 && Math.min(l.b[2], m.b[2]) - Math.max(l.b[0], m.b[0]) > (l.b[2] - l.b[0]) * 0.5);
}
/* Lines of one bubble stay together; bubbles go top to bottom, then left to right. */
function order(ls) {
  const blocks = [];
  ls.sort((a, b) => a.b[1] - b.b[1]);
  for (const l of ls) {
    const k = blocks.find(k => k.some(m => l.b[1] - m.b[3] < Math.max(tall(l.b), tall(m.b)) * 1.1 &&
      Math.min(tall(l.b), tall(m.b)) > Math.max(tall(l.b), tall(m.b)) * 0.5 &&
      Math.min(l.b[2], m.b[2]) - Math.max(l.b[0], m.b[0]) > Math.min(l.b[2] - l.b[0], m.b[2] - m.b[0]) * 0.3));
    if (k) k.push(l); else blocks.push([l]);
  }
  const top = k => Math.min(...k.map(l => l.b[1])), left = k => Math.min(...k.map(l => l.b[0]));
  blocks.sort((a, b) => Math.abs(top(a) - top(b)) < 20 ? left(a) - left(b) : top(a) - top(b));
  return blocks.flat();
}

async function read(bmp) {
  const w = bmp.width, h = bmp.height, g = canvas(w, h);
  g.drawImage(bmp, 0, 0); bmp.close();
  const px = g.getImageData(0, 0, w, h).data;
  const found = (await detect(g.canvas, w, h)).map(b => trim(px, w, b));
  let ls = [];
  for (const row of join(px, w, found)) for (const parts of pieces(px, w, row)) {
    let text = '', sum = 0, n = 0;
    for (const b of parts) {
      const r = await recognise(g.canvas, b);
      if (r.conf < MIN_CONF) continue;
      text += (text ? ' ' : '') + r.text; sum += r.conf * r.text.length; n += r.text.length;
    }
    text = tidy(text);
    const b = [parts[0][0], row[1], parts[parts.length - 1][2], row[3]];
    // a lone character is usually scenery: ask for a clear one
    if (text && (text.length > 1 || (sum / n >= 0.97 && tall(b) >= 22))) ls.push({ text, conf: sum / n, b });
  }
  ls = ls.filter((l, i, all) => !isRuby(l, all));
  return order(ls).map(l => ({ text: l.text, conf: Math.round(l.conf * 1000) / 1000,
    box: [Math.round(l.b[0]), Math.round(l.b[1]), Math.round(l.b[2] - l.b[0]), Math.round(l.b[3] - l.b[1])] }));
}

let queue = Promise.resolve();                   // one job at a time
self.onmessage = ev => {
  const m = ev.data;
  queue = queue.then(async () => {
    try {
      if (!loading) loading = load();
      await loading;
      self.postMessage({ id: m.id, result: m.op === 'read' ? await read(m.bmp) : true });
    } catch (e) {
      self.postMessage({ id: m.id, error: String(e && e.message || e) });
    }
  });
};
