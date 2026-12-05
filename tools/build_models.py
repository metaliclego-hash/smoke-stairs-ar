"""階段室を煙が上る速さと、人が階段を上る速さを比べる AR モデルを作る。

使い方:  py tools/build_models.py
出力:    out/stairs.glb / .usdz（原寸）, out/stairs_mini.glb / .usdz（1/20 模型）

- 折り返し階段 4層分（1F〜4F、各階 3m、高さ 9m）。1F で火災。
- 煙と人が同時にスタート。煙は毎秒 3m で上へ（目安 3〜5m/秒 の遅い側）、
  人は階段で高さ方向に毎秒 0.5m・踊り場では毎秒 1m で歩く。
- 時間は模型でも実物と同じ。各階の到達時間は経路から計算して表示板に書く。
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from artools import (flame_texture, smoke_texture, label_texture, solid_texture, quad, two_sided_sign,
                     box, merge, mesh, add_back_faces, write_glb, write_usdz)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'out')
FPS = 30

FLOOR_H = 3.0            # 階高 (m)
LEVELS = 3               # 1F→4F
TOP = FLOOR_H * LEVELS   # 9m
SMOKE_V = 3.0            # 煙の上昇速度 (m/s)
CLIMB_V = 0.5            # 人が階段を上る速さ（高さ方向, m/s）
WALK_V = 1.0             # 踊り場を歩く速さ (m/s)
START = 1.0              # 煙と人がスタートする時刻 (s)
P_LEVEL = 2              # 人がスタートする階（0=1F, 2=3F）。1F からだとすぐ追い越されて分かりにくい
HOLD = 3.0               # 人が4Fに着いてから最初に戻るまで (s)

# 平面（x: 階段の上る向き, z: 奥行き）
RUN = 2.16               # 1つの階段（8段）の水平長さ
LAND = 1.0               # 中間踊り場の奥行き
FLOOR_D = 1.2            # 各階の踊り場の奥行き
WIDTH = 2.2              # 階段室の幅（階段2本＋すき間）
X0, X1 = -FLOOR_D, RUN + LAND
CX, CZ = (X0 + X1) / 2, WIDTH / 2
ZA, ZB = 0.5, 1.7        # 人が歩く線（行き=z小・帰り=z大）
NSTEP = 8
R = FLOOR_H / 2 / (NSTEP + 1)   # けあげ（9段で1.5m）
G = RUN / NSTEP                 # 踏み面


# ---------------------------------------------------------------- 人の経路
def person_path():
    """(位置, 所要時間) の折れ線。階段は高さ方向 CLIMB_V、平らな所は WALK_V"""
    pts = [np.array([-0.6, P_LEVEL * FLOOR_H, ZA])]
    for k in range(P_LEVEL, LEVELS):
        y = k * FLOOR_H
        pts += [np.array(p, float) for p in [
            (0, y, ZA), (RUN, y + FLOOR_H / 2, ZA), (RUN + LAND / 2, y + FLOOR_H / 2, ZA),
            (RUN + LAND / 2, y + FLOOR_H / 2, ZB), (RUN, y + FLOOR_H / 2, ZB), (0, y + FLOOR_H, ZB),
            (-0.6, y + FLOOR_H, ZB)]]
        if k < LEVELS - 1:
            pts.append(np.array([-0.6, y + FLOOR_H, ZA]))
    seg_t = []
    for a, b in zip(pts, pts[1:]):
        dy = b[1] - a[1]
        seg_t.append(dy / CLIMB_V if dy > 1e-9 else np.linalg.norm(b - a) / WALK_V)
    return pts, np.array(seg_t)


PATH, SEG_T = person_path()
CUM = np.concatenate([[0], np.cumsum(SEG_T)])
LOOP = math.ceil(START + CUM[-1] + HOLD)


def person_at(t):
    """時刻 t の足元の位置と向き（度）"""
    s = np.clip(t - START, 0, CUM[-1])
    i = min(np.searchsorted(CUM, s, side='right') - 1, len(SEG_T) - 1)
    a, b = PATH[i], PATH[i + 1]
    f = (s - CUM[i]) / SEG_T[i]
    d = b - a
    yaw = math.degrees(math.atan2(-d[2], d[0]))
    return a + d * f, yaw


def person_time_to(height):
    """人がその高さの階に着く時刻（スタートからの秒）"""
    for i, p in enumerate(PATH):
        if p[1] >= height - 1e-9:
            return CUM[i]


# ---------------------------------------------------------------- 絵
def person_texture(W=400, H=800):
    """階段を上る人のピクトグラム（右向き）。煙の中でも見えるよう白ふち付きの青"""
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = H / 165                                   # 1cm あたりの画素

    def P(x, y):                                  # x: 中心からcm（右が前）, y: 床からcm
        return (W / 2 + x * s, H - y * s)
    hip, neck, head = (0, 92), (8, 140), (11, 154)
    limbs = [
        [hip, (16, 62), (14, 28), (24, 26)],      # 前の脚（上の段へ）
        [hip, (-6, 50), (-10, 4), (2, 2)],        # 後ろの脚
        [neck, (20, 118), (30, 108)],             # 前の腕
        [neck, (-8, 118), (-18, 100)],            # 後ろの腕
        [hip, neck],                              # 胴
    ]
    for col, extra in (((255, 255, 255, 255), 10), ((25, 110, 240, 255), 0)):
        for ln in limbs:
            d.line([P(*p) for p in ln], fill=col, width=int((13 if ln[-1] == neck else 10) * s + extra), joint='curve')
            for p in ln:
                r = ((13 if ln[-1] == neck else 10) * s + extra) / 2
                q = P(*p)
                d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=col)
        r = 11 * s + extra / 2
        q = P(*head)
        d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=col)
    return img


# ---------------------------------------------------------------- 炎（fire-smoke-ar と同じしくみ。高さは変えない）
FL_H, FL_W, FL_POS = 1.1, 0.8, np.array([-0.75, 0, 1.75])
FL_J = np.linspace(0, FL_H, 5)
FREQ = [1.0, 1.5, 2.5]


def flame_parts(mats, meshes):
    joints = ['Root'] + [f'Root/P{p}J{k}' for p in range(3) for k in range(len(FL_J))]
    jrest = [np.zeros(3)] + [FL_POS + [0, FL_J[k], 0] for p in range(3) for k in range(len(FL_J))]
    COLS, ROWS = 6, 16
    for p in range(3):
        mats.append(dict(name=f'Flame{p}', tex=flame_texture(11 + p * 7, 256, 512), mode='MASK', back=True))
        ang = math.pi * p / 3
        ux = np.array([math.cos(ang), 0, -math.sin(ang)])
        gx, gy = np.meshgrid(np.linspace(0, 1, COLS + 1), np.linspace(0, 1, ROWS + 1))
        gx, gy = gx.reshape(-1), gy.reshape(-1)
        pts = FL_POS + (gx[:, None] - 0.5) * FL_W * ux + gy[:, None] * FL_H * np.array([0, 1, 0])
        faces = []
        for r in range(ROWS):
            for c in range(COLS):
                i = r * (COLS + 1) + c
                faces += [[i, i + 1, i + COLS + 2], [i, i + COLS + 2, i + COLS + 1]]
        s = gy * (len(FL_J) - 1)
        k0 = np.minimum(np.floor(s).astype(int), len(FL_J) - 2)
        f = s - k0
        base = 1 + p * len(FL_J)
        z = np.zeros_like(k0)
        meshes.append(dict(name=f'Flame{p}', pts=pts, uv=np.stack([gx, 1 - gy], 1), faces=np.array(faces),
                           mat=len(mats) - 1, joints=np.stack([base + k0, base + k0 + 1, z, z], 1),
                           weights=np.stack([1 - f, f, z * 0.0, z * 0.0], 1)))

    def pose(t):
        out = [(np.zeros(3), np.ones(3))]
        for p in range(3):
            for k in range(len(FL_J)):
                h = FL_J[k] / FL_H
                ph, lag = p * 2.1 + 0.7, -k * 0.6
                amp = 0.06 * h ** 1.4
                s1 = math.sin(2 * math.pi * FREQ[0] * t + ph + lag)
                s2 = math.sin(2 * math.pi * FREQ[1] * t + ph * 1.7 + lag * 1.3)
                s3 = math.sin(2 * math.pi * FREQ[2] * t + ph * 0.6 + lag * 0.8)
                sx = 1 + (0.03 + 0.10 * h) * (0.6 * s2 + 0.4 * s3)
                out.append((FL_POS + [amp * (0.6 * s1 + 0.4 * s3), FL_J[k], amp * 0.6 * s2], np.array([sx, 1, sx])))
        return out
    return dict(joints=joints, jrest=jrest, pose=pose)


# ---------------------------------------------------------------- 組み立て
def build(scale, label_k, slow=1):
    """scale: 縮尺, label_k: 表示板の拡大率, slow: 時間を何倍に引き伸ばすか（4 = 1/4倍速のスロー再生）"""
    mats, meshes, nodes = [], [], {}

    def mat(name, tex, mode='OPAQUE', lit=False, back=False):
        mats.append(dict(name=name, tex=tex, mode=mode, lit=lit, back=back))
        return len(mats) - 1

    # 階段（コンクリート）
    m_step = mat('Step', solid_texture((196, 194, 188)), lit=True)
    m_slab = mat('Slab', solid_texture((150, 150, 146)), lit=True)
    m_edge = mat('Edge', solid_texture((240, 200, 40)), lit=True)       # 段鼻（黄色）
    steps, slabs, edges = [], [], []
    slabs.append(box(X0, X1, -0.12, 0, 0, WIDTH))                       # 1F の床
    for k in range(LEVELS):
        y = k * FLOOR_H
        for i in range(1, NSTEP + 1):
            top = y + i * R
            steps.append(box((i - 1) * G, i * G, top - R - 0.12, top, 0, 1.0))                  # 行きの階段
            edges.append(box((i - 1) * G, (i - 1) * G + 0.04, top, top + 0.006, 0, 1.0))
            top2 = y + FLOOR_H / 2 + i * R
            steps.append(box(RUN - i * G, RUN - (i - 1) * G, top2 - R - 0.12, top2, 1.2, WIDTH))   # 帰りの階段
            edges.append(box(RUN - (i - 1) * G - 0.04, RUN - (i - 1) * G, top2, top2 + 0.006, 1.2, WIDTH))
        slabs.append(box(RUN, X1, y + FLOOR_H / 2 - 0.15, y + FLOOR_H / 2, 0, WIDTH))           # 中間踊り場
        slabs.append(box(X0, 0, y + FLOOR_H - 0.15, y + FLOOR_H, 0, WIDTH))                     # 上の階の床
    meshes += [mesh('Steps', merge(steps), m_step), mesh('Slabs', merge(slabs), m_slab), mesh('Edges', merge(edges), m_edge)]

    # 炎
    skel = flame_parts(mats, meshes)

    # 煙: 0.3m ごとの帯。煙の先端がその帯に届いたら下から伸びて現れ、ループの終わりで消える
    m_sl = mat('SmokeLayer', smoke_texture(101, alpha=0.15, dark=0.38), 'BLEND', back=True)
    m_ss = mat('SmokeSide', smoke_texture(102, alpha=0.24, dark=0.38), 'BLEND', back=True)
    BAND = 0.3
    nb = int(round(TOP / BAND)) + 4             # 4F の上 1.2m まで
    e = 0.03
    for b in range(nb):
        y0 = b * BAND
        lay = quad([X0 + e, BAND / 2, WIDTH - e], [1, 0, 0], [0, 0, -1], X1 - X0 - 2 * e, WIDTH - 2 * e)
        lay = (lay[0], lay[1] * 2 + [(b * 0.37) % 1, (b * 0.61) % 1], lay[2])
        sides = []
        for p0, ux, w in [([X0 + e, 0, WIDTH - e], [1, 0, 0], X1 - X0 - 2 * e), ([X1 - e, 0, WIDTH - e], [0, 0, -1], WIDTH - 2 * e),
                          ([X1 - e, 0, e], [-1, 0, 0], X1 - X0 - 2 * e), ([X0 + e, 0, e], [0, 0, 1], WIDTH - 2 * e)]:
            q = quad(p0, ux, [0, 1, 0], w, BAND)
            sides.append((q[0], q[1] * [w / 2, BAND / 2] + [0, (b * BAND / 2) % 1], q[2]))
        if b % 2 == 0:                          # 水平の層は 0.6m おき（重なりすぎると人が見えない）
            meshes.append(mesh(f'Smoke{b}', lay, m_sl, node=f'Band{b}'))
        meshes.append(mesh(f'SmokeSide{b}', merge(sides), m_ss, node=f'BandS{b}'))
        t_in = START + y0 / SMOKE_V

        def band(t, y0=y0, t_in=t_in):
            g = np.clip((t - t_in) / (BAND / SMOKE_V), 0, 1)
            if g <= 0:                          # 煙が届く前は全体を消しておく
                return np.array([0, y0, 0]), 0.0, np.full(3, 1e-3)
            return np.array([0, y0, 0]), 0.0, np.array([1, max(g, 1e-3), 1])
        nodes[f'Band{b}'] = band
        nodes[f'BandS{b}'] = band

    # 煙の先端: 濃い煙のかたまりが毎秒 SMOKE_V で上り、人を追い越していく様子を目で追えるようにする
    FH = 0.9
    H_END = nb * BAND
    m_fl = mat('FrontLayer', smoke_texture(103, alpha=0.38, dark=0.33), 'BLEND', back=True)
    m_fs = mat('FrontSide', smoke_texture(104, alpha=0.55, dark=0.33), 'BLEND', back=True)
    fl, fs = [], []
    for k, yy in enumerate((0.2, 0.5, 0.8)):
        q = quad([X0 + e, yy, WIDTH - e], [1, 0, 0], [0, 0, -1], X1 - X0 - 2 * e, WIDTH - 2 * e)
        fl.append((q[0], q[1] * 2 + [k * 0.3, k * 0.45], q[2]))
    for p0, ux, w in [([X0 + e, 0, WIDTH - e], [1, 0, 0], X1 - X0 - 2 * e), ([X1 - e, 0, WIDTH - e], [0, 0, -1], WIDTH - 2 * e),
                      ([X1 - e, 0, e], [-1, 0, 0], X1 - X0 - 2 * e), ([X0 + e, 0, e], [0, 0, 1], WIDTH - 2 * e)]:
        q = quad(p0, ux, [0, 1, 0], w, FH)
        fs.append((q[0], q[1] * [w / 2, FH / 2], q[2]))
    meshes.append(mesh('Front', merge(fl), m_fl, node='Front'))
    meshes.append(mesh('FrontSide', merge(fs), m_fs, node='FrontS'))

    def front(t):
        h = min(SMOKE_V * (t - START), H_END)
        if h <= 0:
            return np.zeros(3), 0.0, np.full(3, 1e-3)
        sy = min(h / FH, 1.0)
        return np.array([0, h - FH * sy, 0]), 0.0, np.array([1, sy, 1])
    nodes['Front'] = front
    nodes['FrontS'] = front

    # 人
    m_p = mat('Person', person_texture(), 'MASK')
    PH, PW = 1.65, 0.825
    front = quad([-PW / 2, 0, 0.01], [1, 0, 0], [0, 1, 0], PW, PH)
    back = quad([PW / 2, 0, -0.01], [-1, 0, 0], [0, 1, 0], PW, PH)
    back = (back[0], back[1] * [-1, 1] + [1, 0], back[2])           # 裏から見ても進む向きを向く
    meshes.append(mesh('Person', merge([front, back]), m_p, node='Person'))
    nodes['Person'] = lambda t: (*person_at(t), np.ones(3))

    # 表示板（模型では読めるよう label_k 倍に大きく）
    def sign(name, lines, center, w, h, colors=None, anchor_right=False):
        w, h = w * label_k, h * label_k
        c = np.array(center, float)
        if anchor_right:
            c[0] -= w / 2
        i = mat(name, label_texture(lines, colors=colors), 'MASK')
        meshes.append(mesh(name, two_sided_sign(c, w, h, (0, 1)), i))
    yellow, sky = (255, 214, 60), (120, 190, 255)
    for k in range(1, LEVELS + 1):
        h = k * FLOOR_H
        ts = h / SMOKE_V
        if k < P_LEVEL:
            sub = f'煙 {ts:.0f}秒'
        elif k == P_LEVEL:
            sub = f'人はここからスタート　煙 {ts:.0f}秒'
        else:
            sub = f'煙 {ts:.0f}秒　人 {person_time_to(h):.0f}秒'
        sign(f'Floor{k + 1}', [f'{k + 1}F（高さ{h:g}m）', sub],
             [X0 - 0.1, h + 1.0, WIDTH], 1.5, 0.375, colors=[(255, 255, 255), yellow], anchor_right=True)
    sign('Floor1', ['1F　火災発生', f'煙がここから上へ（人は{P_LEVEL + 1}Fから同時スタート）'], [X0 - 0.1, 1.0, WIDTH],
         1.5, 0.375, anchor_right=True)
    info = ['煙は人より速く上る', f'煙 毎秒{SMOKE_V:g}m　人（階段）毎秒{CLIMB_V:g}m']
    if slow != 1:
        info = [f'スロー再生（{slow}分の1の速さ）', f'煙 毎秒{SMOKE_V:g}m　人（階段）毎秒{CLIMB_V:g}m']
    sign('Info', info,
         [X1 + 0.1 + 0.9 * label_k, 1.6, WIDTH], 1.8, 0.45, colors=[(255, 255, 255), sky])

    # スローは動きが遅いぶんコマ数を半分にしてファイルを軽くする（それでも実時間あたりのなめらかさは上）
    sc = dict(mats=mats, meshes=meshes, nodes=nodes, skel=skel, loop=LOOP * slow, fps=FPS if slow == 1 else 15, scale=scale)
    add_back_faces(sc, lambda m: m.get('back'))
    # 置いた位置の真ん中に階段室がくるよう、全体を水平にずらす
    shift = np.array([-CX, 0, -CZ])
    for m in meshes:
        if not m.get('node'):
            m['pts'] = m['pts'] + shift
    for k, fn in list(nodes.items()):
        nodes[k] = (lambda fn: lambda t: (lambda r: (np.asarray(r[0]) + shift, r[1], r[2]))(fn(t / slow)))(fn)
    skel['jrest'] = [skel['jrest'][0]] + [j + shift for j in skel['jrest'][1:]]
    pose0 = skel['pose']
    skel['pose'] = lambda t: [pose0(t / slow)[0]] + [(tr + shift, s) for tr, s in pose0(t / slow)[1:]]
    return sc


def report():
    print(f'ループ {LOOP} 秒（スタート {START}s）')
    for k in range(1, LEVELS + 1):
        h = k * FLOOR_H
        tp = f'{person_time_to(h):.1f}s' if k > P_LEVEL else ('スタート' if k == P_LEVEL else '-')
        print(f'  {k + 1}F {h:g}m: 煙 {h / SMOKE_V:.1f}s / 人 {tp}')


def main():
    os.makedirs(OUT, exist_ok=True)
    report()
    person_texture().save(os.path.join(OUT, 'person_preview.png'))
    for name, scale, lk in (('stairs', 1.0, 1.0), ('stairs_mini', 0.05, 3.0)):
        for slow, suffix in ((1, ''), (4, '_slow')):
            sc = build(scale, lk, slow)
            write_glb(os.path.join(OUT, f'{name}{suffix}.glb'), sc)
            write_usdz(os.path.join(OUT, f'{name}{suffix}.usdz'), sc)


if __name__ == '__main__':
    main()
