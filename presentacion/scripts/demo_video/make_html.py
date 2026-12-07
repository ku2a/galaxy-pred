"""Export the demo cells of main.ipynb to standalone HTML, screenshot them with headless Chrome and extract
the consultar(...) output PNGs. Run from the repo root: python presentacion/scripts/demo_video/make_html.py"""
import base64, json, os, subprocess, copy
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build')
os.makedirs(f'{S}/html', exist_ok=True); os.makedirs(f'{S}/shots', exist_ok=True)
nb = json.load(open('main.ipynb'))
cells = nb['cells']
def find(pred):
    return next(i for i, c in enumerate(cells) if pred(''.join(c['source'])))
picks = {
    'code_faiss': find(lambda s: s.startswith('import faiss') and 'def build_index' in s),
    'q4002': find(lambda s: s.startswith('consultar(4002)')),
    'q679': find(lambda s: s.startswith('consultar(679)')),
    'q3565': find(lambda s: s.startswith('consultar(3565')),
    'quintil': find(lambda s: s.startswith('# ¿Fallan más los kNN en las galaxias raras?')),
}
print(picks)
CSS = """<style>
body { background:#fff; }
.jp-Notebook { padding: 10px 20px !important; }
.jp-Cell { max-width: none !important; }
.jp-InputArea-editor, .highlight pre, .jp-InputArea pre { font-size: 15px !important; line-height: 1.45 !important; }
.jp-OutputArea-output table { font-size: 22px !important; }
.jp-OutputArea-output img { max-width: none !important; width: 1500px; }
</style>
<script>
window.addEventListener('load', () => {
  const pre = document.querySelector('.jp-InputArea-editor pre, .highlight pre');
  const out = {};
  if (pre) {
    const r = pre.getBoundingClientRect();
    const lines = pre.innerText.split('\\n');
    out.pre = {x: r.x, y: r.y, w: r.width, h: r.height, n: lines.length};
    out.lines = lines;
  }
  const t = document.querySelector('.jp-OutputArea-output table');
  if (t) { out.rows = [...t.querySelectorAll('tr')].map(tr => { const r = tr.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }); }
  const doc = document.querySelector('.jp-Notebook').getBoundingClientRect();
  out.doc = [doc.x, doc.y, doc.width, doc.height];
  const d = document.createElement('div'); d.id = 'RECTS'; d.textContent = JSON.stringify(out); document.body.appendChild(d); d.style.display='none';
});
</script>"""
for name, i in picks.items():
    mini = copy.deepcopy(nb); mini['cells'] = [cells[i]]
    p = f'{S}/html/{name}.ipynb'; json.dump(mini, open(p, 'w'))
    subprocess.run(['jupyter', 'nbconvert', '--to', 'html', '--log-level', 'ERROR', p], check=True)
    h = f'{S}/html/{name}.html'; t = open(h).read().replace('</head>', CSS + '</head>'); open(h, 'w').write(t)

    # headless Chrome: screenshot (2x) + element positions
    chrome = ['google-chrome', '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={S}/chrome',
              '--window-size=1600,1700', '--virtual-time-budget=3000']
    subprocess.run(chrome + ['--hide-scrollbars', '--force-device-scale-factor=2', f'--screenshot={S}/shots/{name}.png',
                             f'file://{h}'], check=True, capture_output=True)
    dom = subprocess.run(chrome + ['--dump-dom', f'file://{h}'], check=True, capture_output=True, text=True).stdout
    rects = dom.split('<div id="RECTS"')[1].split('>', 1)[1].split('</div>')[0]
    open(f'{S}/shots/{name}.json', 'w').write(rects.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>'))
    # raw output PNG of the consultar(...) cells
    if name.startswith('q'):
        for o in cells[i]['outputs']:
            if 'image/png' in o.get('data', {}):
                open(f'{S}/shots/c_{name[1:]}.png', 'wb').write(base64.b64decode(o['data']['image/png']))
