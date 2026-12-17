"""Characters: Hunyuan3D-2 (high-resolution shape) + texture, with the color transferred to the full mesh.
uso: hy_worker.py pasta_do_projeto grade passos etapa(geo|tex) seed"""
import sys, os, gc
pasta, octree, passos, etapa, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
sys.path.insert(0, "/kaggle/temp/Hunyuan3D-2")
import numpy as np, torch, trimesh
from PIL import Image
ultra = sys.argv[-1] == "ultra"

def projetar(m):
    """Paints the photo pixels onto the visible vertices (approximate orthographic projection)."""
    from scipy.ndimage import binary_erosion
    from hy3dgen.rembg import BackgroundRemover
    V, N = np.asarray(m.vertices), np.asarray(m.vertex_normals)
    base = np.asarray(m.visual.vertex_colors)[:, :3].astype(np.float32)
    alvo, peso = base.copy(), np.zeros(len(V), np.float32)
    c, tam = (V.min(0) + V.max(0)) / 2, np.ptp(V, axis=0).max()
    for arquivo, angulos in (("ref_0", [0]), ("vista_back", [180]), ("vista_left", [90, -90]), ("vista_right", [90, -90])):
        f = f"{pasta}/{arquivo}.png"
        if not os.path.exists(f):
            continue
        im = Image.open(f).convert("RGBA")
        if np.asarray(im)[..., 3].min() == 255:
            im = BackgroundRemover()(im.convert("RGB")).convert("RGBA")
        a = np.asarray(im); H, W = a.shape[:2]
        mask = a[..., 3] > 200
        ys, xs = np.nonzero(mask)
        dentro = binary_erosion(mask, iterations=3)
        def proj(g):
            t = np.radians(g)
            d = np.array([np.sin(t), 0, np.cos(t)])
            u = (V - c) @ np.array([np.cos(t), 0, -np.sin(t)])
            px = xs.min() + (u - u.min()) / np.ptp(u) * np.ptp(xs)
            py = ys.min() + (V[:, 1].max() - V[:, 1]) / np.ptp(V[:, 1]) * np.ptp(ys)
            return d, px.round().astype(int), py.round().astype(int)
        def iou(g):  # nas laterais, escolhe o lado cuja silhueta bate com a foto
            _, px, py = proj(g)
            s = np.zeros((128, 128), bool); r = s.copy()
            s[py * 128 // H, px * 128 // W] = True
            r[ys * 128 // H, xs * 128 // W] = True
            return (s & r).sum() / (s | r).sum()
        d, px, py = proj(max(angulos, key=iou))
        z, k = (V - c) @ d, (py // 2) * W + px // 2
        zmax = np.full(k.max() + 1, -np.inf); np.maximum.at(zmax, k, z)
        w = np.clip((N @ d - 0.25) / 0.5, 0, 1) * (z >= zmax[k] - 0.01 * tam) * dentro[py, px]
        s = w > peso
        alvo[s], peso[s] = a[py[s], px[s], :3], w[s]
    cor = base + (alvo - base) * peso[:, None]
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=cor.round().astype(np.uint8))

def trancar(cls):
    """Carrega um modelo por vez entre os processos (protege a RAM)."""
    import fcntl
    original = cls.from_pretrained
    def carregar(*a, **k):
        with open("/tmp/openmesh_carga.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            return original(*a, **k)
    cls.from_pretrained = carregar

def prog(n, msg):
    print(f"PROG {n} {msg}", flush=True)

def livre():
    gc.collect(); torch.cuda.empty_cache()

def salvar(malha, nome):
    malha.export(f"{pasta}/tmp_{nome}")
    os.replace(f"{pasta}/tmp_{nome}", f"{pasta}/{nome}")

def caixa(v):
    a, b = np.asarray(v).min(0), np.asarray(v).max(0)
    return (a + b) / 2, (b - a)

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover, FaceReducer
trancar(Hunyuan3DDiTFlowMatchingPipeline)

img = Image.open(f"{pasta}/ref_0.png")
if img.mode != "RGBA" or np.asarray(img)[..., 3].min() == 255:
    prog(8, "Removing background")
    img = BackgroundRemover()(img.convert("RGB"))
img = img.convert("RGBA")

if etapa == "geo":
    vistas = {"front": img}
    for v in ("left", "back", "right"):
        f = f"{pasta}/vista_{v}.png"
        if os.path.exists(f):
            o = Image.open(f).convert("RGBA")
            if np.asarray(o)[..., 3].min() == 255:
                o = BackgroundRemover()(o.convert("RGB")).convert("RGBA")
            vistas[v] = o
    mv = len(vistas) > 1
    prog(12, "Loading shape model")
    shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv" if mv else "tencent/Hunyuan3D-2",
        **({"subfolder": "hunyuan3d-dit-v2-mv", "variant": "fp16"} if mv else {}))
    prog(20, f"Generating shape (grid {octree})")
    hi = shape(image=vistas if mv else img, num_inference_steps=passos, octree_resolution=octree, num_chunks=8000,
               generator=torch.manual_seed(seed))[0]
    del shape; livre()
    
    prog(45, "Cleaning mesh")
    hi = DegenerateFaceRemover()(FloaterRemover()(hi))
    print("faces da malha completa:", len(hi.faces), flush=True)
    prog(50, "Creating light version for the viewer")
    low = FaceReducer()(hi, max_facenum=60000)
    
    salvar(low, "leve.glb"); salvar(low, "previa.glb"); salvar(hi, "geo.glb")
    prog(100, "Pronto"); sys.exit(0)

hi = trimesh.load(f"{pasta}/geo.glb", force="mesh", process=False)
low = trimesh.load(f"{pasta}/leve.glb", force="mesh", process=False)
prog(55, "Loading texture model")
from hy3dgen.texgen import Hunyuan3DPaintPipeline
trancar(Hunyuan3DPaintPipeline)
paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2",
    subfolder="hunyuan3d-paint-v2-0" if ultra else "hunyuan3d-paint-v2-0-turbo")
if hasattr(paint, "enable_model_cpu_offload"):
    paint.enable_model_cpu_offload()
prog(62, "Painting texture")
tex = paint(low, image=img)
del paint; livre()

prog(88, "Transferring color to the full mesh")
ch, eh = caixa(hi.vertices); ct, et = caixa(tex.vertices)
if not np.allclose(eh / eh.max(), et / et.max(), atol=0.05):
    raise ValueError("a malha pintada saiu em outro eixo")
n = int(min(6_000_000, max(2_000_000, 2 * len(hi.vertices))))
pts, _, cor = trimesh.sample.sample_surface(tex, n, sample_color=True)
from scipy.spatial import cKDTree
_, i = cKDTree((pts - ct) / et.max()).query((np.asarray(hi.vertices) - ch) / eh.max(), workers=-1)
hi.visual = trimesh.visual.ColorVisuals(hi, vertex_colors=np.asarray(cor)[i])
if ultra:
    prog(92, "Projetando as suas fotos")
    from scipy.spatial import cKDTree
    previa = FaceReducer()(hi.copy(), max_facenum=300000)
    _, j = cKDTree(hi.vertices).query(previa.vertices, workers=-1)
    previa.visual = trimesh.visual.ColorVisuals(previa, vertex_colors=np.asarray(hi.visual.vertex_colors)[j])
    projetar(hi); projetar(previa); tex = previa
salvar(tex, "previa.glb"); salvar(hi, "modelo.glb")
prog(98, "Saving")