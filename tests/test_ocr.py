#!/usr/bin/env python3
"""One combined check of public/ocr in Chromium. SHOTS=<folder of game pictures>; skips the shots if missing."""
import functools, glob, http.server, os, sys, threading
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
OCR_DIR = os.environ.get('OCR_DIR', os.path.join(HERE, '..', 'public', 'ocr'))
SHOTS = os.environ.get('SHOTS', '')
CSP = "default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; img-src 'self' data:; font-src 'self'; style-src 'self' 'unsafe-inline'"
PAGE = b'<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,"><link rel="stylesheet" href="/font/font.css"><script src="/ocr/ocr.js"></script>'
D = '島クリエイターを使って島の開発工事を始めよっかな？'
S = '島クリエイターの準備ができました！工事中は必ずヘルメットを着用し安全第一で作業をしましょう！'
# end of file name -> (box, exact lines or None, strings that must be there)
CASES = [
    ('1qn9dy-904d419b', None, None, ['AM 0:20', '12月29日']),
    ('hy69f4-e6477787', None, None, ['AM 0:24', '12月29日']),
    ('o8ql5v-daa2ba8e', None, None, ['AM 0:24', '島クリエイター', 'しまう', 'えらぶ']),
    ('u3j5wc-3ba7db00', None, D, []),
    ('es3d76-5f38bae4', None, '工事を始めるお片付けサービス使い方を見るやめとく' + D, []),
    ('es3d76-5f38bae4', [380, 740, 1160, 320], D, []),
    ('es3d76-5f38bae4', [1350, 300, 500, 400], '工事を始めるお片付けサービス使い方を見るやめとく', []),
    ('10g2yj-4ed19f92', None, '島クリエイターの準備ができました！', []),
    ('0bfly0-c15a6d03', None, S, []),
    ('0bfly0-c15a6d03', [360, 660, 1200, 340], S, []),
    ('tduxfn-94a93dd0', None, None, ['AM 0:24', '12月29日']),
    ('nj0xlf-7da6280e', [0, 0, 100, 100], '', []),
    ('su0fpk-ef6b243c', None, '', []),
    ('bm492f-03717236', None, '', []),
    ('mykcg3-6d305248', None, None, ['AM 0:31', '12月29日']),
]
SYN = ['10,000ベル', '1,980ベル', '56,743ベル 払う', 'PM 11:58', '3月17日', '所持金 208,469ベル', '50,000ベルを 引き出す', 'たぬきマイル 3,200']

class H(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, p):
        p = p.split('?')[0]
        for pre, d in (('/ocr/', OCR_DIR), ('/font/', os.path.join(HERE, 'testfont')), ('/shots/', SHOTS)):
            if d and p.startswith(pre):
                return os.path.join(d, os.path.basename(p))
        return '/nonexistent'
    def do_GET(self):
        if self.path != '/':
            return super().do_GET()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.send_header('Content-Length', str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)
    def end_headers(self):
        self.send_header('Content-Security-Policy', CSP)
        super().end_headers()
    def log_message(self, *a):
        pass

bad = 0
def check(name, ok, info=''):
    global bad
    bad += not ok
    print('OK' if ok else 'NG', name, info, flush=True)

srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f'http://127.0.0.1:{srv.server_port}'

names = os.listdir(OCR_DIR)
big = [n for n in names if os.path.getsize(os.path.join(OCR_DIR, n)) >= 25 * 1024 * 1024]
total = sum(os.path.getsize(os.path.join(OCR_DIR, n)) for n in names)
check('file sizes', not big and total < 40e6, f'{total / 1e6:.1f} MB {big}')

with sync_playwright() as p:
    exe = sorted(glob.glob('/opt/pw-browsers/chromium-*/chrome-linux*/chrome'))
    br = p.chromium.launch(executable_path=exe[-1] if exe else None)
    pg = br.new_page()
    errs, hosts = [], []
    pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.on('request', lambda q: hosts.append(q.url) if not q.url.startswith((base, 'data:')) else None)
    pg.goto(base + '/')
    r = pg.evaluate('''async () => { const t = performance.now(); const a = OCR.load(), b = OCR.load(); await a; await b; await OCR.load();
        return [Math.round(performance.now() - t), crossOriginIsolated] }''')
    check('load', r[1] is False, f'{r[0]} ms, crossOriginIsolated={r[1]}')

    # digits and prices, drawn with a rounded font, small and large, through each kind of source
    draw = '''async ([t, ink, bg, size, kind]) => {
        const F = `700 ${size}px "M PLUS Rounded 1c"`; await document.fonts.load(F, t);
        const c = kind === 'offscreen' ? new OffscreenCanvas(1000, 200) : Object.assign(document.createElement('canvas'), { width: 1000, height: 200 });
        const g = c.getContext('2d'); g.fillStyle = bg; g.fillRect(0, 0, 1000, 200); g.fillStyle = ink; g.font = F; g.fillText(t, 80, 120);
        const s = kind === 'bitmap' ? await createImageBitmap(c) : kind === 'frame' ? new VideoFrame(c, { timestamp: 0 }) : c;
        const p = OCR.read(s, { box: [40, 30, 900, 150] }); const r = await p; if (s.close) s.close(); return r }'''
    kinds = ['canvas', 'offscreen', 'bitmap', 'frame']
    for i, t in enumerate(SYN):
        for j, (ink, bg) in enumerate((('#7b6a4c', '#fffbe0'), ('#ffffff', '#1e4d6b'), ('#6b5a33', '#ffe97a'))):
            k = kinds[(i + j) % 4]
            r = pg.evaluate(draw, [t, ink, bg, 30 if (i + j) % 2 else 44, k])
            got = ''.join(l['text'] for l in r['lines'])
            inside = all(l['box'][0] >= 40 and l['box'][1] >= 30 and 0 <= l['conf'] <= 1 for l in r['lines'])
            check(f'drawn {t} ({k})', got.replace(' ', '') == t.replace(' ', '') and inside, got)

    files = {f: f for f in (os.listdir(SHOTS) if os.path.isdir(SHOTS) else [])}
    if not files:
        print('SKIP shots: set SHOTS to the folder of game pictures')
    for i, (key, box, exact, has) in enumerate(CASES if files else []):
        f = next((n for n in files if key in n), None)
        if not f:
            print('SKIP', key)
            continue
        r = pg.evaluate('''async ([u, box]) => {
            const im = new Image(); im.src = u; await im.decode();
            const c = document.createElement('canvas'); c.width = im.width; c.height = im.height; c.getContext('2d').drawImage(im, 0, 0);
            let worst = 0, last = performance.now(); const t = setInterval(() => { const n = performance.now(); worst = Math.max(worst, n - last); last = n }, 10);
            const r = await OCR.read(c, { box }); clearInterval(t); r.worst = Math.round(worst); return r }''', ['/shots/' + f, box])
        lines = [l['text'] for l in r['lines']]
        text = ''.join(lines)
        ok = all(any(h in l for l in lines) for h in has) and (exact is None or text == exact)
        check(f'shot {key} {box or "full"}', ok, f"{r['ms']} ms, longest page stall {r['worst']} ms, {lines}")
        if i == 4:
            check('page is not blocked', r['worst'] < 400, f"{r['worst']} ms")
    check('no other host', not hosts, str(hosts[:3]))
    check('no page or CSP errors', not errs, str(errs[:3]))
    br.close()
print('ALL OK' if not bad else f'{bad} NG')
sys.exit(1 if bad else 0)
