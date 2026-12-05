"""AR モデル作りの共通部品（fire-smoke-ar の build_models.py から切り出し・拡張）

シーン記述 sc = dict(
    mats   = [dict(name, tex: PIL.Image, mode 'OPAQUE'|'MASK'|'BLEND', lit: bool)],
    meshes = [dict(name, pts[m], uv(v=0 が画像の上), faces, mat, normals(任意), node(任意), joints/weights(任意))],
    nodes  = {ノード名: t -> (位置(3), Y軸回りの角度[度], 拡大率(3))}   … ノード1つにメッシュ1つ
    skel   = None | dict(joints=[パス], jrest=[位置], pose=t -> [(位置, 拡大率)])
    loop, fps, scale (全体の縮尺。1=原寸)
)
"""
import io, json, math, os, shutil, struct, tempfile, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = 'C:/Windows/Fonts/BIZ-UDGothicB.ttc'


# ---------------------------------------------------------------- テクスチャ
def fbm(h, w, seed, octaves=5, base=4, tile=False):
    """値ノイズの fBm（0..1）。tile=True で上下左右が継ぎ目なくつながる"""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, n + 1))
        if tile:
            g[-1, :] = g[0, :]
            g[:, -1] = g[:, 0]
        img = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        acc += amp * np.asarray(img, float) / 255
        tot += amp
        amp *= 0.5
    return acc / tot


def flame_texture(seed, W=512, H=1024):
    """炎の絵（RGBA）。下端が床、上端ちょうどに最も高い炎の先"""
    y = np.linspace(1, 0, H)[:, None] * np.ones((1, W))
    x = np.linspace(-1, 1, W)[None, :] * np.ones((H, 1))
    rng = np.random.default_rng(seed)
    n = fbm(H, W, seed, 5, 3)
    wob = (fbm(H, 1, seed + 1, 4, 3)[:, :1] - 0.5)
    xs = x + wob * 0.55 * y
    tongues = [(rng.uniform(-0.06, 0.06), 1.0, 0.42)]
    for cx in (-0.62, -0.38, 0.38, 0.62):
        tongues.append((cx + rng.uniform(-0.06, 0.06), rng.uniform(0.42, 0.62) * (1.25 - abs(cx) * 0.6),
                        rng.uniform(0.22, 0.30)))
    for cx in (-0.18, 0.2):
        tongues.append((cx + rng.uniform(-0.05, 0.05), rng.uniform(0.70, 0.86), rng.uniform(0.26, 0.32)))
    f = np.full((H, W), -1.0)
    for cx, top, wid in tongues:
        t = np.clip(y / top, 0, 1)
        hw = wid * (1 - t) ** 1.25 * (1 + 1.8 * t) * np.clip(y / 0.06, 0, 1) ** 0.5
        cxx = cx * (1 - 0.35 * t) + rng.uniform(-0.12, 0.12) * t ** 2
        f = np.maximum(f, np.where(y < top, (hw - np.abs(xs - cxx)) / np.maximum(wid, 1e-3), -1))
    f = f + (n - 0.5) * (0.14 + 0.30 * y)
    alpha = f > 0
    inner = np.clip(f * 1.4, 0, 1) * (1 - 0.6 * y)
    c_out, c_mid, c_in = np.array([200, 40, 10]), np.array([255, 130, 20]), np.array([255, 236, 150])
    t1 = np.clip(inner * 2, 0, 1)[..., None]
    t2 = np.clip(inner * 2 - 1, 0, 1)[..., None]
    rgb = (c_out * (1 - t1) + c_mid * t1) * (1 - t2) + c_in * t2
    rgb = rgb * (0.85 + 0.3 * n[..., None])
    r0 = np.where(alpha.any(1))[0][0]
    rgba = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)[r0:]
    return Image.fromarray(rgba, 'RGBA').resize((W, H), Image.BILINEAR)


def smoke_texture(seed, S=512, alpha=0.30, dark=0.42):
    n = fbm(S, S, seed, 5, 4, tile=True)
    n = (n - n.min()) / (n.max() - n.min())
    g = (dark + 0.25 * n) * 255
    a = (alpha * (0.45 + 1.1 * n)).clip(0, 1) * 255
    return Image.fromarray(np.dstack([g, g * 0.98, g * 0.95, a]).astype(np.uint8), 'RGBA')


def label_texture(lines, W=1024, H=256, fg=(255, 255, 255), bg=(20, 20, 20, 235), sizes=None, colors=None):
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([4, 4, W - 5, H - 5], radius=H // 8, fill=bg)
    sizes = list(sizes or [int(H * 0.42)] + [int(H * 0.22)] * (len(lines) - 1))
    colors = colors or [fg] * len(lines)
    # 枠（左右に余白）に入りきらない行は文字を小さくする
    for i, t in enumerate(lines):
        while sizes[i] > 10 and d.textlength(t, font=ImageFont.truetype(FONT, sizes[i])) > W * 0.92:
            sizes[i] -= 2
    total = sum(sizes) + 10 * (len(lines) - 1)
    yy = (H - total) / 2
    for s, t, c in zip(sizes, lines, colors):
        f = ImageFont.truetype(FONT, s)
        w = d.textlength(t, font=f)
        d.text(((W - w) / 2, yy), t, font=f, fill=c)
        yy += s + 10
    return img


def solid_texture(rgb):
    return Image.new('RGBA', (8, 8), (*rgb, 255))


def png(img):
    b = io.BytesIO()
    img.save(b, 'PNG', optimize=True)
    return b.getvalue()


# ---------------------------------------------------------------- 形
def quad(p0, ux, uy, w, h):
    """左下 p0, 右向き ux, 上向き uy のクアッド（表は ux×uy 方向）"""
    p0, ux, uy = (np.asarray(v, float) for v in (p0, ux, uy))
    pts = np.array([p0, p0 + ux * w, p0 + ux * w + uy * h, p0 + uy * h], float)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    return pts, uv, np.array([[0, 1, 2], [0, 2, 3]])


def two_sided_sign(center, w, h, facing):
    """文字が裏から鏡文字にならないよう背中合わせの2枚。facing は表側の水平向き (fx, fz)"""
    fx, fz = facing
    right = np.array([fz, 0, -fx])
    up = np.array([0, 1, 0])
    f = np.array([fx, 0, fz])
    c = np.asarray(center, float)
    a = quad(c - right * w / 2 - up * h / 2 + f * 0.002, right, up, w, h)
    b = quad(c + right * w / 2 - up * h / 2 - f * 0.002, -right, up, w, h)
    return merge([a, b])


def box(x0, x1, y0, y1, z0, z1):
    """面ごとに頂点を分けた直方体（法線つき・外向き）"""
    P, N, F = [], [], []
    for axis in range(3):
        for side in (0, 1):
            n = np.zeros(3)
            n[axis] = 1 if side else -1
            lo = np.array([x0, y0, z0])
            hi = np.array([x1, y1, z1])
            c = np.where(np.arange(3) == axis, hi if side else lo, 0)
            a1, a2 = [i for i in range(3) if i != axis]
            corners = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = c.copy()
                p[a1] = (lo, hi)[u][a1]
                p[a2] = (lo, hi)[v][a2]
                corners.append(p)
            k = len(P)
            P += corners
            N += [n] * 4
            tri = [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            # 外向きになるよう巻き方向をそろえる
            if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), n) < 0:
                tri = [t[::-1] for t in tri]
            F += tri
    return np.array(P), np.full((len(P), 2), 0.5), np.array(F), np.array(N)


def merge(parts):
    """(pts, uv, faces[, normals]) をまとめて1つに"""
    P, U, F, N, off = [], [], [], [], 0
    has_n = all(len(p) > 3 for p in parts)
    for p in parts:
        P.append(p[0])
        U.append(p[1])
        F.append(p[2] + off)
        if has_n:
            N.append(p[3])
        off += len(p[0])
    out = [np.concatenate(P), np.concatenate(U), np.concatenate(F)]
    if has_n:
        out.append(np.concatenate(N))
    return tuple(out)


def mesh(name, geom, mat, **kw):
    m = dict(name=name, pts=geom[0], uv=geom[1], faces=geom[2], mat=mat, **kw)
    if len(geom) > 3:
        m['normals'] = geom[3]
    return m


def add_back_faces(sc, which):
    """裏向きの面を実際に足す（AR Quick Look は doubleSided が効かないことがある）。which(mat) が真の材質のみ"""
    for m in sc['meshes']:
        if not which(sc['mats'][m['mat']]):
            continue
        n = len(m['pts'])
        m['pts'] = np.concatenate([m['pts'], m['pts']])
        m['uv'] = np.concatenate([m['uv'], m['uv']])
        m['faces'] = np.concatenate([m['faces'], m['faces'][:, ::-1] + n])
        if 'normals' in m:
            m['normals'] = np.concatenate([m['normals'], -m['normals']])
        for k in ('joints', 'weights'):
            if k in m:
                m[k] = np.concatenate([m[k], m[k]])


def yaw_quat(deg):
    a = math.radians(deg) / 2
    return np.array([0, math.sin(a), 0, math.cos(a)])


# ---------------------------------------------------------------- GLB
def write_glb(path, sc):
    U = sc.get('scale', 1.0)
    FPS, LOOP = sc['fps'], sc['loop']
    bin_ = bytearray()
    views, accs = [], []

    def view(data, target=None):
        while len(bin_) % 4:
            bin_.append(0)
        v = {'buffer': 0, 'byteOffset': len(bin_), 'byteLength': len(data)}
        bin_.extend(data)
        if target:
            v['target'] = target
        views.append(v)
        return len(views) - 1

    def acc(arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = {'bufferView': view(arr.tobytes(), target), 'componentType': ctype, 'count': int(arr.shape[0]), 'type': typ}
        if minmax:
            a['min'] = arr.min(0).tolist()
            a['max'] = arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    F, U16, U32 = 5126, 5123, 5125
    images = [{'bufferView': view(png(m['tex'])), 'mimeType': 'image/png'} for m in sc['mats']]
    textures = [{'source': i, 'sampler': 0} for i in range(len(images))]
    materials, used_unlit = [], False
    for i, m in enumerate(sc['mats']):
        mt = {'name': m['name'], 'pbrMetallicRoughness': {'baseColorTexture': {'index': i}, 'metallicFactor': 0,
                                                          'roughnessFactor': 1}}
        if m['mode'] != 'OPAQUE':
            mt['alphaMode'] = m['mode']
        if m['mode'] == 'MASK':
            mt['alphaCutoff'] = 0.5
        if not m.get('lit'):
            mt['extensions'] = {'KHR_materials_unlit': {}}
            used_unlit = True
        materials.append(mt)

    nodes, meshes, roots, skins = [], [], [], []
    samplers, channels = [], []
    N = int(round(LOOP * FPS))
    times = np.arange(N + 1, dtype=np.float32) / FPS
    a_t = acc(times[:, None], F, 'SCALAR', None, True)

    def anim(node_i, chan, data):
        data = np.asarray(data, np.float32)
        if np.allclose(data, data[0], atol=1e-6):
            return data[0]
        samplers.append({'input': a_t, 'output': acc(data, F, 'VEC3' if data.shape[1] == 3 else 'VEC4'),
                         'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': node_i, 'path': chan}})
        return data[0]

    sk = sc.get('skel')
    if sk:
        J = sk['joints']
        for i, jn in enumerate(J):
            nd = {'name': jn.split('/')[-1], 'translation': (sk['jrest'][i] * U).tolist()}
            if i == 0:
                nd['children'] = list(range(1, len(J)))
            nodes.append(nd)
        roots.append(0)
        ibm = []
        for r in sk['jrest']:
            m = np.eye(4)
            m[:3, 3] = -r * U
            ibm.append(m.T.reshape(-1))
        skins.append({'joints': list(range(len(J))), 'inverseBindMatrices': acc(np.array(ibm, np.float32), F, 'MAT4'),
                      'skeleton': 0})
        frames = [sk['pose'](float(t) % LOOP) for t in times]
        for i in range(1, len(J)):
            anim(i, 'translation', [fr[i][0] * U for fr in frames])
            anim(i, 'scale', [fr[i][1] for fr in frames])

    for m in sc['meshes']:
        attrs = {'POSITION': acc((m['pts'] * U).astype(np.float32), F, 'VEC3', 34962, True),
                 'TEXCOORD_0': acc(m['uv'].astype(np.float32), F, 'VEC2', 34962)}
        if 'normals' in m:
            attrs['NORMAL'] = acc(m['normals'].astype(np.float32), F, 'VEC3', 34962)
        if 'joints' in m:
            attrs['JOINTS_0'] = acc(m['joints'].astype(np.uint16), U16, 'VEC4', 34962)
            attrs['WEIGHTS_0'] = acc(m['weights'].astype(np.float32), F, 'VEC4', 34962)
        meshes.append({'name': m['name'], 'primitives': [{'attributes': attrs, 'material': m['mat'],
                       'indices': acc(m['faces'].reshape(-1).astype(np.uint32), U32, 'SCALAR', 34963)}]})
        nd = {'name': m['name'], 'mesh': len(meshes) - 1}
        if 'joints' in m:
            nd['skin'] = 0
        nodes.append(nd)
        ni = len(nodes) - 1
        roots.append(ni)
        if m.get('node'):
            fn = sc['nodes'][m['node']]
            fr = [fn(float(t) % LOOP) for t in times]
            nd['translation'] = anim(ni, 'translation', [np.asarray(f[0]) * U for f in fr]).tolist()
            nd['rotation'] = anim(ni, 'rotation', [yaw_quat(f[1]) for f in fr]).tolist()
            nd['scale'] = anim(ni, 'scale', [f[2] for f in fr]).tolist()

    gltf = {
        'asset': {'version': '2.0', 'generator': 'artools.py'},
        'scene': 0, 'scenes': [{'nodes': roots}],
        'nodes': nodes, 'meshes': meshes, 'materials': materials, 'textures': textures, 'images': images,
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}],
        'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': 0}],
    }
    if used_unlit:
        gltf['extensionsUsed'] = ['KHR_materials_unlit']
    if channels:
        gltf['animations'] = [{'name': 'loop', 'samplers': samplers, 'channels': channels}]
    if skins:
        gltf['skins'] = skins
    while len(bin_) % 4:
        bin_.append(0)
    gltf['buffers'][0]['byteLength'] = len(bin_)
    js = json.dumps(gltf, separators=(',', ':'), ensure_ascii=False).encode()
    js += b' ' * ((4 - len(js) % 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
        f.write(struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_))
    print(f'{path}: {os.path.getsize(path) / 1e6:.2f} MB')


# ---------------------------------------------------------------- USDZ
def write_usdz(path, sc):
    from pxr import Usd, UsdGeom, UsdSkel, UsdShade, Sdf, Gf, Vt, UsdUtils
    CM = 100.0 * sc.get('scale', 1.0)          # USD は cm 単位
    FPS, LOOP = sc['fps'], sc['loop']
    work = tempfile.mkdtemp(prefix='usdz_')
    name = os.path.splitext(os.path.basename(path))[0]
    usdc = os.path.join(work, f'{name}.usdc')
    stage = Usd.Stage.CreateNew(usdc)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    nf = int(round(LOOP * FPS))
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(nf)
    root = UsdGeom.Xform.Define(stage, '/Root')
    stage.SetDefaultPrim(root.GetPrim())
    UsdSkel.Root.Define(stage, '/Root/Model')

    mats = []
    for i, m in enumerate(sc['mats']):
        fn = f'{name}_{i}.png'
        m['tex'].save(os.path.join(work, fn))
        p = f'/Root/Model/Materials/{m["name"]}'
        mat = UsdShade.Material.Define(stage, p)
        st = UsdShade.Shader.Define(stage, f'{p}/UV')
        st.CreateIdAttr('UsdPrimvarReader_float2')
        st.CreateInput('varname', Sdf.ValueTypeNames.String).Set('st')
        tx = UsdShade.Shader.Define(stage, f'{p}/Tex')
        tx.CreateIdAttr('UsdUVTexture')
        tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(fn)
        tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st.CreateOutput('result', Sdf.ValueTypeNames.Float2))
        wrap = 'repeat' if m['mode'] == 'BLEND' else 'clamp'
        tx.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set(wrap)
        tx.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set(wrap)
        rgb = tx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        a = tx.CreateOutput('a', Sdf.ValueTypeNames.Float)
        s = UsdShade.Shader.Define(stage, f'{p}/Surface')
        s.CreateIdAttr('UsdPreviewSurface')
        # 発光ではなく diffuse で色を出す（発光はカメラ映像に加算されて白っぽくなる）
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        if m['mode'] != 'OPAQUE':
            s.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(a)
        if m['mode'] == 'MASK':
            s.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.5)
        s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0 if not m.get('lit') else 0.85)
        mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
        mats.append(mat)

    skel = None
    sk = sc.get('skel')
    if sk:
        skel = UsdSkel.Skeleton.Define(stage, '/Root/Model/Skel')
        J = sk['joints']
        skel.CreateJointsAttr(Vt.TokenArray(J))
        bind = [Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*(r * CM).tolist())) for r in sk['jrest']]
        skel.CreateBindTransformsAttr(Vt.Matrix4dArray(bind))
        skel.CreateRestTransformsAttr(Vt.Matrix4dArray(bind))
        an = UsdSkel.Animation.Define(stage, '/Root/Model/Skel/Anim')
        an.CreateJointsAttr(Vt.TokenArray(J))
        ta, ra, sa = an.CreateTranslationsAttr(), an.CreateRotationsAttr(), an.CreateScalesAttr()
        for f in range(nf + 1):
            ps = sk['pose']((f / FPS) % LOOP)
            ta.Set(Vt.Vec3fArray([Gf.Vec3f(*(tr * CM).tolist()) for tr, _ in ps]), f)
            ra.Set(Vt.QuatfArray([Gf.Quatf(1, 0, 0, 0)] * len(ps)), f)
            sa.Set(Vt.Vec3hArray([Gf.Vec3h(*[float(v) for v in s]) for _, s in ps]), f)
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([an.GetPath()])

    for m in sc['meshes']:
        parent = '/Root/Model'
        if m.get('node'):
            x = UsdGeom.Xform.Define(stage, f'/Root/Model/{m["node"]}X')
            fn = sc['nodes'][m['node']]
            fr = [fn((f / FPS) % LOOP) for f in range(nf + 1)]
            ops = [(x.AddTranslateOp(), [Gf.Vec3d(*(np.asarray(v[0]) * CM).tolist()) for v in fr], [np.asarray(v[0]) for v in fr]),
                   (x.AddRotateYOp(), [float(v[1]) for v in fr], [np.array([v[1]]) for v in fr]),
                   (x.AddScaleOp(), [Gf.Vec3f(*[float(s) for s in v[2]]) for v in fr], [np.asarray(v[2]) for v in fr])]
            for op, vals, raw in ops:
                if all(np.allclose(r, raw[0], atol=1e-6) for r in raw):
                    op.Set(vals[0])
                else:
                    for f, v in enumerate(vals):
                        op.Set(v, f)
            parent = str(x.GetPath())
        me = UsdGeom.Mesh.Define(stage, f'{parent}/{m["name"]}')
        pts = m['pts'] * CM
        me.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        me.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m['faces'])))
        me.CreateFaceVertexIndicesAttr(Vt.IntArray(m['faces'].reshape(-1).astype(int).tolist()))
        me.CreateSubdivisionSchemeAttr('none')
        me.CreateDoubleSidedAttr(False)
        if 'normals' in m:
            me.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(m['normals'].astype(np.float32)))
            me.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        pad = 20 * sc.get('scale', 1.0) if 'joints' in m else 0
        lo, hi = pts.min(0) - pad, pts.max(0) + pad
        me.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
        uv = m['uv'].copy()
        uv[:, 1] = 1 - uv[:, 1]                 # glTF は v=0 が画像の上、USD は t=0 が下
        pv = UsdGeom.PrimvarsAPI(me).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
        if 'joints' in m:
            b = UsdSkel.BindingAPI.Apply(me.GetPrim())
            b.CreateSkeletonRel().SetTargets([skel.GetPath()])
            b.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
            b.CreateJointIndicesPrimvar(False, 4).Set(Vt.IntArray(m['joints'].reshape(-1).astype(int).tolist()))
            b.CreateJointWeightsPrimvar(False, 4).Set(Vt.FloatArray(m['weights'].reshape(-1).astype(float).tolist()))
        UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(mats[m['mat']])

    stage.GetRootLayer().Save()
    if os.path.exists(path):
        os.remove(path)
    ok = UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(usdc), path)
    shutil.rmtree(work, ignore_errors=True)
    print(f'{path}: {"ok" if ok else "FAILED"} ({os.path.getsize(path) / 1e6:.2f} MB)')
    check_usdz(path)


def check_usdz(path):
    """USD 標準バリデータ + ARKit の USDZ 要件（無圧縮・64バイト境界・先頭が usdc）"""
    from pxr import Usd, UsdValidation
    problems = []
    ctx = UsdValidation.ValidationContext(UsdValidation.ValidationRegistry().GetOrLoadAllValidators())
    for e in ctx.Validate(Usd.Stage.Open(path)):
        problems.append(f'{e.GetName()}: {e.GetMessage()[:200]}')
    raw = open(path, 'rb').read()
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if not infos[0].filename.endswith('.usdc'):
            problems.append('first file is not the usdc layer')
        for i in infos:
            if i.compress_type != zipfile.ZIP_STORED:
                problems.append(f'{i.filename}: compressed')
            n, e = struct.unpack('<HH', raw[i.header_offset + 26:i.header_offset + 30])
            if (i.header_offset + 30 + n + e) % 64:
                problems.append(f'{i.filename}: not 64-byte aligned')
    for p in problems:
        print('  ', p)
    print('  USDZ check:', 'PASS' if not problems else 'FAIL')
