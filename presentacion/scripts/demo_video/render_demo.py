"""Build the silent demo video from real notebook screenshots and outputs (camera moves over still images)."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, 'build')
SHOTS = OUT = f'{S}/shots'
DEST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'demo.mp4')
W, H, FPS, FADE = 1920, 1080, 30, 0.5
DPR = 2  # device scale factor used for the screenshots
FONT = '/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf'
YELLOW, RED, GREEN = (255, 214, 0), (209, 73, 91), (46, 157, 91)


def font(size):
    return ImageFont.truetype(FONT, size)


def rects(name):
    return json.load(open(f'{SHOTS}/{name}.json'))


def trim(im, pad=30):
    """Crop white margins."""
    a = np.asarray(im.convert('L'))
    ys, xs = np.where(a < 250)
    return im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                    min(xs.max() + pad, im.width), min(ys.max() + pad, im.height)))


def highlight(im, box, color=YELLOW, alpha=90, width=6):
    """Translucent marker + outline over box=(x0, y0, x1, y1)."""
    im = im.convert('RGBA')
    over = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    d.rectangle(box, fill=color + (alpha,))
    d.rectangle(box, outline=color + (255,), width=width)
    return Image.alpha_composite(im, over).convert('RGB')


# ---------------------------------------------------------------- sources
def code_source():
    im = Image.open(f'{SHOTS}/code_faiss.png').convert('RGB')
    r = rects('code_faiss')
    pre, lines = r['pre'], r['lines']
    lh = 15 * 1.45  # CSS line-height in px
    top = pre['y'] + (pre['h'] - lh * (len(lines) - 1)) / 2  # vertical padding of the <pre>

    def line_box(text):
        i = next(k for k, l in enumerate(lines) if text in l)
        y0 = (top + i * lh) * DPR
        return i, (pre['x'] * DPR + 4, y0 - 4, (pre['x'] + pre['w']) * DPR - 4, y0 + lh * DPR + 4)

    doc_h = (pre['y'] + pre['h'] + 20) * DPR
    im = im.crop((0, 0, im.width, int(doc_h)))
    i_flat, box_flat = line_box('faiss.IndexFlatIP')
    i_valid, box_valid = line_box('valid = ')
    i_bi = next(k for k, l in enumerate(lines) if l.startswith('def build_index'))
    i_fn = next(k for k, l in enumerate(lines) if l.startswith('def filter_neighbors'))
    y = lambda i: (top + i * lh) * DPR
    x0 = (pre['x'] - 60) * DPR
    views = {
        'all': (0, 0, im.width, im.height),
        'build': (x0, y(i_bi) - 30, x0 + 2050, y(i_bi) - 30 + 2050 * H / W),
        'filter': (x0, y(i_fn) - 30, x0 + 2050, y(i_fn) - 30 + 2050 * H / W),
    }
    return im, box_flat, box_valid, views


def query_source(name, out_png):
    """Input line (screenshot) stacked over the raw output PNG of the cell."""
    shot = Image.open(f'{SHOTS}/{name}.png').convert('RGB')
    r = rects(name)
    strip = shot.crop((0, 0, shot.width, int((r['pre']['y'] + r['pre']['h'] + 14) * DPR)))
    out = Image.open(out_png).convert('RGB')
    scale = out.width / strip.width
    strip = strip.resize((out.width, int(strip.height * scale)), Image.LANCZOS)
    im = Image.new('RGB', (out.width, strip.height + out.height), 'white')
    im.paste(strip, (0, 0))
    im.paste(out, (0, strip.height))
    return im, strip.height


def quintil_source():
    im = Image.open(f'{SHOTS}/quintil.png').convert('RGB')
    r = rects('quintil')
    rows = r['rows']
    # rows[0:2] are header rows; then quintiles 1..5
    def box(k):
        x, y, w, h = rows[k]
        return (x * DPR - 10, y * DPR, (x + w) * DPR + 10, (y + h) * DPR)
    im = highlight(im, box(2), GREEN, 70)
    im = highlight(im, box(6), RED, 70)
    doc = r['doc']
    return im.crop((0, 0, int(1500 * DPR * 0.75), int((doc[1] + doc[3] + 10) * DPR)))


def title_card():
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    d.text((140, 330), 'Cazagalaxias · demo', font=font(110), fill=(20, 20, 30))
    d.text((146, 490), 'El cuaderno main_colab.ipynb, ya ejecutado (resultados precalculados)',
           font=font(44), fill=(70, 75, 90))
    d.text((146, 560), 'kNN con FAISS sobre 5.000 galaxias de Galaxy10 DECaLS', font=font(44), fill=(70, 75, 90))
    d.rectangle((140, 660, 560, 668), fill=(242, 181, 68))
    d.text((146, 700), 'Equipo H · Proyecto 10', font=font(36), fill=(120, 125, 140))
    return im


# ---------------------------------------------------------------- camera
def fit_view(view, im):
    """Expand view to 16:9 around its center."""
    x0, y0, x1, y1 = view
    w, h = x1 - x0, y1 - y0
    if w / h > W / H:
        h = w * H / W
    else:
        w = h * W / H
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def render_view(im, view):
    x0, y0, x1, y1 = fit_view(view, im)
    sw, sh = x1 - x0, y1 - y0
    # crop with white padding outside the source
    canvas = Image.new('RGB', (int(round(sw)), int(round(sh))), 'white')
    ix0, iy0 = max(int(x0), 0), max(int(y0), 0)
    ix1, iy1 = min(int(x1), im.width), min(int(y1), im.height)
    if ix1 > ix0 and iy1 > iy0:
        canvas.paste(im.crop((ix0, iy0, ix1, iy1)), (ix0 - int(x0), iy0 - int(y0)))
    return canvas.resize((W, H), Image.LANCZOS)


def ease(t):
    t = min(max(t, 0), 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return tuple(p + (q - p) * t for p, q in zip(a, b))


class Scene:
    """keys: list of (time, view, image) holds; moves of `move` seconds between consecutive holds."""
    def __init__(self, dur, keys, caption, move=1.2):
        self.dur, self.keys, self.caption, self.move = dur, keys, caption, move

    def frame(self, t):
        k = 0
        while k + 1 < len(self.keys) and t >= self.keys[k + 1][0]:
            k += 1
        t0, v0, im0 = self.keys[k]
        if k > 0:
            tp, vp, imp = self.keys[k - 1]
            a = ease((t - t0) / self.move)
            if a < 1:
                view = lerp(vp, v0, a)
                if imp is im0:
                    return render_view(im0, view)
                # image swap (e.g. highlight appears): crossfade on the same move
                return Image.blend(render_view(imp, view), render_view(im0, view), a)
        return render_view(im0, v0)


SHOW_CAPTIONS = False  # on-screen captions (disabled: the narration is live)


def caption(frame, text, alpha=1.0):
    if not SHOW_CAPTIONS or not text or alpha <= 0:
        return frame
    f = font(34)
    d = ImageDraw.Draw(frame)
    tw = d.textlength(text, font=f)
    over = Image.new('RGBA', frame.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    od.rounded_rectangle((36, H - 96, 36 + tw + 48, H - 36), 14, fill=(20, 23, 31, int(215 * alpha)))
    od.text((60, H - 89), text, font=f, fill=(255, 255, 255, int(255 * alpha)))
    return Image.alpha_composite(frame.convert('RGBA'), over).convert('RGB')


# ---------------------------------------------------------------- storyboard
def build():
    scenes = []
    tc = title_card()
    scenes.append(Scene(5, [(0, (0, 0, W, H), tc)], None))

    code, box_flat, box_valid, cv = code_source()
    code_flat = highlight(code, box_flat)
    code_valid = highlight(code, box_valid)
    scenes.append(Scene(17, [(0, cv['all'], code), (3.5, cv['build'], code_flat),
                             (10, cv['filter'], code_valid)],
                        'Código: índice FAISS (similitud coseno) y filtro de copias', move=1.5))

    def query_scene(name, png, dur, caption_text, zooms):
        im, sh = query_source(name, png)
        full = (0, 0, im.width, im.height)
        keys = [(0, full, im)] + [(t, (x0, y0 + sh, x1, y1 + sh), im if hl is None else highlight(im, (hl[0], hl[1] + sh, hl[2], hl[3] + sh), hlc, alpha=0, width=5))
                                   for t, (x0, y0, x1, y1), hl, hlc in zooms]
        return Scene(dur, keys, caption_text)

    # coordinates below are in output-PNG pixels (2112 x 770 figures)
    scenes.append(query_scene('q4002', f'{OUT}/c_4002.png', 11, 'Consulta #4002 · de canto: acierto (rareza baja: puesto 4219)', [
        (5, (380, -10, 2112, 965), (1312, 4, 1702, 42), YELLOW),
    ]))
    scenes.append(query_scene('q679', f'{OUT}/c_679.png', 9, 'Consulta #679 · fusión: acierto', [
        (4.5, (0, 30, 2112, 350), None, None),
    ]))
    scenes.append(query_scene('q3565', f'{OUT}/c_3565.png', 18, 'Consulta #3565 · la más rara: falla (dice «Merging»)', [
        (5, (300, -10, 2112, 1010), (1283, 4, 1654, 42), YELLOW),
        (10, (0, 40, 1250, 700), (195, 400, 290, 495), RED),
    ]))

    q = quintil_source()
    scenes.append(Scene(13, [(0, (0, 0, q.width, q.height), q)],
                        'Rareza sin etiquetas → acierto del kNN: 74 % (típicas) frente a 46 % (raras)'))
    return scenes


def main():
    scenes = build()
    total = sum(s.dur for s in scenes)
    print(f'duración: {total} s')
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
                           '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', DEST],
                          stdin=subprocess.PIPE)
    frames_dir = f'{S}/frames'; os.makedirs(frames_dir, exist_ok=True)
    start = 0
    for si, sc in enumerate(scenes):
        n = int(round(sc.dur * FPS))
        for fi in range(n):
            t = fi / FPS
            fr = caption(sc.frame(t), sc.caption, ease((t - 0.3) / 0.5))
            # fade from/to black-free white between scenes
            if si > 0 and t < FADE:
                prev = scenes[si - 1]
                pf = caption(prev.frame(prev.dur), prev.caption)
                fr = Image.blend(pf, fr, ease(t / FADE))
            ff.stdin.write(fr.tobytes())
            if fi == int(n * 0.8):
                fr.save(f'{frames_dir}/{si:02d}_{start + t:05.1f}s.png')
        start += sc.dur
    ff.stdin.close(); ff.wait()
    print('ok', DEST)


if __name__ == '__main__':
    main()
