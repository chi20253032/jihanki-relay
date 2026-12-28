/* window.OCR - in-browser Japanese OCR (PP-OCRv6 + onnxruntime-web, in a Web Worker).
   await OCR.load();  await OCR.read(source, {box:[x,y,w,h]|null}) -> {lines:[{text,conf,box}], ms} */
(function () {
  'use strict';
  var here = document.currentScript && document.currentScript.src || new URL('ocr/ocr.js', location.href).href;
  var worker = null, ready = null, waits = new Map(), seq = 0;

  function fail(e) {
    waits.forEach(function (p) { p.no(e); });
    waits.clear();
    if (worker) worker.terminate();
    worker = null; ready = null;               // the next load() starts again
  }
  function ask(msg, transfer) {
    return new Promise(function (ok, no) {
      msg.id = ++seq;
      waits.set(msg.id, { ok: ok, no: no });
      worker.postMessage(msg, transfer || []);
    });
  }
  function load() {
    if (ready) return ready;
    var w = worker = new Worker(new URL('worker.js', here));
    w.onmessage = function (ev) {
      var p = waits.get(ev.data.id);
      if (!p) return;
      waits.delete(ev.data.id);
      if (ev.data.error) p.no(new Error(ev.data.error)); else p.ok(ev.data.result);
    };
    w.onerror = function (ev) { if (w === worker) fail(new Error('OCR worker: ' + (ev.message || 'could not start'))); };
    ready = ask({ op: 'load' }).then(function () {}, function (e) { fail(e); throw e; });
    return ready;
  }
  async function read(source, opt) {
    var t0 = performance.now();
    var W = source.displayWidth || source.videoWidth || source.width;
    var H = source.displayHeight || source.videoHeight || source.height;
    var b = opt && opt.box || [0, 0, W, H];
    var x = Math.max(0, Math.floor(b[0])), y = Math.max(0, Math.floor(b[1]));
    var w = Math.min(W, Math.ceil(b[0] + b[2])) - x, h = Math.min(H, Math.ceil(b[1] + b[3])) - y;
    if (!(w >= 4 && h >= 4)) return { lines: [], ms: 0 };
    // Copy the picture first, so the caller may close or redraw the source at once.
    var bmp = await createImageBitmap(source, x, y, w, h);
    try { await load(); } catch (e) { bmp.close(); throw e; }
    var lines = await ask({ op: 'read', bmp: bmp }, [bmp]);
    lines.forEach(function (l) { l.box[0] += x; l.box[1] += y; });
    return { lines: lines, ms: Math.round(performance.now() - t0) };
  }
  window.OCR = { load: load, read: read };
})();
