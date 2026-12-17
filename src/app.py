"""OpenMesh: server (FastAPI) + GPU queue. Text or photos -> TRELLIS -> finishing in Rust."""
import os, sys, re, io, json, time, shutil, subprocess, secrets, threading, queue, urllib.request, traceback, contextlib
import numpy as np, trimesh
sys.path.insert(0, "/kaggle/temp/TRELLIS")
import torch
from PIL import Image
from easydict import EasyDict as edict
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
import uvicorn

PROJ = "/kaggle/working/projetos"
RUST = "/kaggle/temp/openmesh/target/release/malha3d"
HTML = "/kaggle/temp/index.html"
PYH = "/kaggle/temp/envhy/bin/python"
HYW = "/kaggle/temp/hy_worker.py"
HYOK = "/kaggle/temp/envhy/OK"
TOKEN = secrets.token_urlsafe(9)
ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
CHAVES = ("_xyz", "_features_dc", "_scaling", "_rotation", "_opacity")
os.makedirs(PROJ, exist_ok=True)

# ---------- backup optional Hugging Face backup ----------
api = REPO = None
if os.environ.get("HF_TOKEN"):
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=os.environ["HF_TOKEN"])
        REPO = api.whoami()["name"] + "/openmesh-projetos"
        api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
        for f in api.list_repo_files(REPO, repo_type="dataset"):
            if "--worker" not in sys.argv and "/" in f and not os.path.exists(f"{PROJ}/{f}"):
                hf_hub_download(REPO, f, repo_type="dataset", local_dir=PROJ)
        print("Backup active at", REPO)
    except Exception as e:
        print("WARNING: backup disabled:", e); api = None

def backup(pid):
    if api:
        try:
            with trava("backup"):
                api.upload_folder(folder_path=f"{PROJ}/{pid}", path_in_repo=pid, repo_id=REPO,
                              repo_type="dataset", ignore_patterns=["tmp_*"])
        except Exception as e:
            print("backup failed:", e)

# ---------- models (MULTI-GPU: each process sees only its own GPU) ----------
import gc, fcntl
G0 = G1 = "cuda:0"
M = {}

@contextlib.contextmanager
def trava(nome):
    """Trava entre processos: evita dois carregamentos juntos estourarem a RAM."""
    with open(f"/tmp/openmesh_{nome}.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield

def trellis_gpu(sim):
    """sim=False unloads TRELLIS (frees VRAM and RAM). Loading is on demand."""
    if not sim:
        M.clear(); gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def modelo(texto):
    global postprocessing_utils, render_utils
    if texto not in M:
        trellis_gpu(False)
        with trava("carga"):
            from trellis.pipelines import TrellisImageTo3DPipeline, TrellisTextTo3DPipeline
            from trellis.utils import postprocessing_utils, render_utils
            cls, nome = ((TrellisTextTo3DPipeline, "TRELLIS-text-xlarge") if texto
                         else (TrellisImageTo3DPipeline, "TRELLIS-image-large"))
            M[texto] = cls.from_pretrained("microsoft/" + nome)
            M[texto].cuda()
    return M[texto]

# ---------- projetos ----------
def p(pid, *a):
    return os.path.join(PROJ, pid, *a)

def ler(pid):
    with open(p(pid, "estado.json")) as f:
        return json.load(f)

def salvar(pid, **kv):
    if not os.path.isdir(p(pid)):
        return {}
    e = ler(pid) if os.path.exists(p(pid, "estado.json")) else {}
    e.update(kv)
    with open(p(pid, "tmp_estado.json"), "w") as f:
        json.dump(e, f, ensure_ascii=False)
    os.replace(p(pid, "tmp_estado.json"), p(pid, "estado.json"))
    return e

def projetos():
    return sorted((d for d in os.listdir(PROJ) if ID.match(d) and os.path.exists(p(d, "estado.json"))), reverse=True)

def trocar(obj, destino):
    tmp = os.path.join(os.path.dirname(destino), "tmp_" + os.path.basename(destino))
    obj.export(tmp); os.replace(tmp, destino)

def acabar(pid, o):
    salvar(pid, prog=85, msg="Finishing in Rust")
    glb = p(pid, "modelo.glb") if os.path.exists(p(pid, "modelo.glb")) else p(pid, "geo.glb")
    r = subprocess.run([RUST, glb, p(pid, "tmp_final"), str(o["mm"]), str(int(o["faces"])), "1" if o["reparar"] else "0"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("Acabamento falhou: " + (r.stderr or r.stdout)[-300:])
    with open(p(pid, "tmp_final", "relatorio.json")) as f:
        rel = json.load(f)
    shutil.rmtree(p(pid, "final"), ignore_errors=True); os.replace(p(pid, "tmp_final"), p(pid, "final"))
    salvar(pid, status="pronto", prog=100, msg="", rel=rel, previa=os.path.exists(p(pid, "previa.glb")),
           geo=os.path.exists(p(pid, "geo.glb")), tex=os.path.exists(p(pid, "modelo.glb")), v=time.time_ns()); backup(pid)

def personagem(pid, etapa):
    e = ler(pid); o = e["opc"]
    if not os.path.exists(HYOK):
        raise RuntimeError("The character module is not installed (see its setup cell in the notebook).")
    salvar(pid, status="gerando", prog=5, msg="Freeing the GPU")
    trellis_gpu(False)
    seed = e["seed"] if etapa == "geo" else e.get("seed_tex", e["seed"])
    cmd = [PYH, "-u", HYW, p(pid), str(o["detalhe"]), str(o["passos"]), etapa, str(seed)] + (["ultra"] if o.get("ultra") else [])
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                          env=dict(os.environ))
    log = []
    for l in pr.stdout:
        log.append(l)
        if l.startswith("PROG "):
            _, n, m = l.rstrip().split(" ", 2)
            salvar(pid, prog=int(n), msg=m)
        else:
            print(l, end="", flush=True)
    if pr.wait():
        raise RuntimeError("Character failed: " + "".join(log[-8:])[-350:])

def amostrar(e, pid, coords=None, seed=0):
    """Runs TRELLIS in stages. Without coords: creates the structure and mesh. With coords: appearance only."""
    texto = e["modo"] == "texto"
    pipe, dev = modelo(texto), G0
    n = int(e["opc"]["passos"])
    ss = {"steps": n, "cfg_strength": 7.5}
    sl = {"steps": n, "cfg_strength": 7.5 if texto else 3}
    with torch.cuda.device(dev), torch.no_grad():
        if texto:
            ims, cond = [None], pipe.get_cond([e["prompt"]])
        else:
            ims = [pipe.preprocess_image(Image.open(p(pid, r))) for r in e["refs"]]
            cond = pipe.get_cond(ims); cond["neg_cond"] = cond["neg_cond"][:1]
        multi = lambda nome: (pipe.inject_sampler_multi_image(nome, len(ims), n, mode="stochastic")
                              if len(ims) > 1 else contextlib.nullcontext())
        torch.manual_seed(seed)
        novo = coords is None
        if novo:
            with multi("sparse_structure_sampler"):
                coords = pipe.sample_sparse_structure(cond, 1, ss)
        else:
            coords = coords.to(dev)
        with multi("slat_sampler"):
            slat = pipe.sample_slat(cond, coords, sl)
        out = pipe.decode_slat(slat, ["mesh"] if novo else ["gaussian"])
    return coords.cpu(), out["mesh" if novo else "gaussian"][0]

EIXO = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

def geometria(pid):
    e = ler(pid); o = e["opc"]
    salvar(pid, status="gerando", prog=10, msg="Generating geometry (no texture)")
    coords, mesh = amostrar(e, pid, seed=e["seed"])
    with torch.cuda.device(G0):
        v, f = postprocessing_utils.postprocess_mesh(
            mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(), simplify=float(o["simplify"]) > 0,
            simplify_ratio=float(o["simplify"]), fill_holes=True, verbose=False)
    np.savez(p(pid, "tmp_malha.npz"), v=v, f=f, coords=coords.numpy())
    os.replace(p(pid, "tmp_malha.npz"), p(pid, "malha.npz"))
    trocar(trimesh.Trimesh(v @ EIXO, f, process=False), p(pid, "geo.glb"))

def textura(pid):
    """Paints the approved mesh. The geometry (malha.npz) is read-only here, never rewritten."""
    e = ler(pid); o = e["opc"]
    salvar(pid, status="gerando", prog=20, msg="Generating appearance")
    d = np.load(p(pid, "malha.npz"))
    _, gs = amostrar(e, pid, torch.from_numpy(d["coords"]), e.get("seed_tex", e["seed"]))
    salvar(pid, prog=55, msg="Baking texture")
    with torch.cuda.device(G0):
        for k in CHAVES:
            setattr(gs, k, getattr(gs, k).to(G0))
        v, f, uv = postprocessing_utils.parametrize_mesh(d["v"], d["f"])
        obs, ext, itr = render_utils.render_multiview(gs, resolution=1024, nviews=100)
        t = postprocessing_utils.bake_texture(
            v, f, uv, obs, [np.any(x > 0, axis=-1) for x in obs],
            [x.cpu().numpy() for x in ext], [x.cpu().numpy() for x in itr],
            texture_size=int(o["textura"]), mode="opt", lambda_tv=0.01, verbose=False)
    im = Image.fromarray(t)
    mat = trimesh.visual.material.PBRMaterial(roughnessFactor=1.0, baseColorTexture=im)
    vis = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    trocar(trimesh.Trimesh(v @ EIXO, f, visual=vis, process=False), p(pid, "modelo.glb"))
    Image.fromarray(obs[0]).resize((384, 384)).save(p(pid, "thumb.png"))

def processar(pid):
    e = ler(pid); o = e["opc"]; etapa = e.get("pedir", "geo"); ini = time.time()
    if etapa != "acabar":
        if e["modo"] == "personagem":
            personagem(pid, etapa)
        else:
            (geometria if etapa == "geo" else textura)(pid)
        if etapa == "geo":  # the old texture does not match the new geometry
            for a in ("modelo.glb",):
                if os.path.exists(p(pid, a)):
                    os.remove(p(pid, a))
        salvar(pid, **{"t_" + etapa: round(time.time() - ini, 1)}, pedir="acabar")
    acabar(pid, o)

fila = queue.Queue()

def falhou(pid, ex):
    ok = os.path.exists(p(pid, "final", "modelo.glb"))  # the previous version stays valid
    salvar(pid, status="pronto" if ok else "erro", msg=str(ex)[:300])

def servir_worker():
    """Roda dentro do processo de cada placa: recebe um projeto por linha."""
    for linha in sys.stdin:
        pid = linha.strip()
        try:
            if os.path.exists(p(pid, "estado.json")):
                processar(pid)
        except Exception as ex:
            traceback.print_exc()
            falhou(pid, ex)
            trellis_gpu(False)
        finally:
            torch.cuda.empty_cache()
        print("@@FIM", flush=True)

def despachante(gpu, nucleos):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
           "OMP_NUM_THREADS": str(nucleos), "MKL_NUM_THREADS": str(nucleos), "OPENBLAS_NUM_THREADS": str(nucleos)}
    pr = None
    while True:
        pid = fila.get()  # the first free GPU takes the next project
        try:
            if pr is None or pr.poll() is not None:
                pr = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--worker"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace", env=env)
            salvar(pid, status="gerando", prog=1, msg=f"Na GPU {gpu}")
            pr.stdin.write(pid + "\n"); pr.stdin.flush()
            for l in pr.stdout:
                if "@@FIM" in l:
                    break
                print(f"[GPU{gpu}] {l}", end="", flush=True)
            else:
                pr.wait()
                raise RuntimeError(f"The GPU {gpu} process crashed (exit code {pr.returncode}). Likely out of memory.")
        except Exception as ex:
            traceback.print_exc()
            falhou(pid, ex)

def iniciar():
    total = max(1, torch.cuda.device_count())
    n = max(1, min(total, int(os.environ.get("OPENMESH_WORKERS", total))))
    for gpu in range(n):
        threading.Thread(target=despachante, args=(gpu, max(1, os.cpu_count() // n)), daemon=True).start()
    print(f"{n} GPU(s) working in parallel, {os.cpu_count()} CPU cores split between them")

# ---------- API ----------
app = FastAPI()

@app.middleware("http")
async def acesso(req: Request, nxt):
    if req.cookies.get("k") == TOKEN:
        return await nxt(req)
    if req.query_params.get("k") == TOKEN:
        r = RedirectResponse("/")
        r.set_cookie("k", TOKEN, httponly=True, samesite="lax", secure=True, max_age=86400 * 7)
        return r
    return PlainTextResponse("Access denied. Use the full link shown in the notebook.", status_code=401)

@app.get("/")
def pagina():
    with open(HTML, encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/api/tasks")
def listar():
    return [ler(d) for d in projetos()]

def limpar(o):
    return {"passos": max(4, min(80, int(o["passos"]))), "simplify": max(0.0, min(0.98, float(o["simplify"]))),
            "textura": 2048 if int(o["textura"]) >= 2048 else 1024, "mm": max(5.0, min(1000.0, float(o["mm"]))),
            "faces": max(0, int(o["faces"])), "reparar": bool(o["reparar"]),
            "detalhe": max(256, min(640, int(o.get("detalhe", 512)))), "pintar": bool(o.get("pintar", True)), "ultra": bool(o.get("ultra", False))}

@app.post("/api/tasks")
async def criar(modo: str = Form(...), prompt: str = Form(""), seed: int = Form(-1), passos: int = Form(12),
                simplify: float = Form(0.0), textura: int = Form(1024), mm: float = Form(100),
                faces: int = Form(0), reparar: bool = Form(True), detalhe: int = Form(512),
                pintar: bool = Form(True), ultra: bool = Form(False), vistas: str = Form(""), fotos: list[UploadFile] = File(default=[])):
    prompt = prompt.strip()[:600]
    if modo not in ("texto", "imagem", "personagem"):
        raise HTTPException(400, "Invalid mode.")
    if modo == "texto" and not prompt:
        raise HTTPException(400, "Describe what you want to create.")
    if modo in ("imagem", "personagem") and not fotos:
        raise HTTPException(400, "Upload at least one photo.")
    vs = vistas.split(",") if modo == "personagem" and vistas else []
    if vs and (len(vs) != len(fotos) or "front" not in vs or len(set(vs)) != len(vs)
               or not set(vs) <= {"front", "left", "back", "right"}):
        raise HTTPException(400, "The front photo is required.")
    pid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    os.makedirs(p(pid))
    refs = []
    if modo in ("imagem", "personagem"):
        for i, f in enumerate(fotos[:(len(vs) or 1) if modo == "personagem" else 10]):
            im = Image.open(io.BytesIO(await f.read()))
            im.thumbnail((1536, 1536))
            nome = f"vista_{vs[i]}.png" if vs and vs[i] != "front" else "ref_0.png" if vs else f"ref_{i}.png"
            im.save(p(pid, nome)); refs.append(nome)
    seed = seed if seed >= 0 else secrets.randbelow(2**31)
    opc = limpar(dict(passos=passos, simplify=simplify, textura=textura, mm=mm, faces=faces, reparar=reparar, detalhe=detalhe, pintar=pintar, ultra=ultra))
    e = salvar(pid, id=pid, modo=modo, prompt=prompt, refs=refs, seed=seed, opc=opc, pedir="geo", status="fila", prog=0, msg="")
    backup(pid); fila.put(pid)
    return e

def parado(pid):
    if not ID.match(pid) or not os.path.exists(p(pid, "estado.json")):
        raise HTTPException(404, "Project not found.")
    e = ler(pid)
    if e["status"] in ("fila", "gerando"):
        raise HTTPException(409, "This model is still being generated.")
    return e

def enfileirar(pid, **kv):
    e = salvar(pid, status="fila", prog=0, msg="", **kv)
    fila.put(pid)
    return e

@app.post("/api/tasks/{pid}/textura")
async def pintar_textura(pid: str, req: Request):
    e = parado(pid)
    if not e.get("geo"):
        raise HTTPException(409, "Legacy project: regenerate the model before generating a texture.")
    opc = limpar({**e["opc"], **await req.json(), **{k: e["opc"][k] for k in ("passos", "simplify", "detalhe")}})
    return enfileirar(pid, pedir="tex", opc=opc, seed_tex=secrets.randbelow(2**31))

@app.post("/api/tasks/{pid}/refazer")
async def refazer(pid: str, req: Request):
    e = parado(pid)
    b = await req.json()
    opc = limpar({**e["opc"], **b})
    mudou = any(opc[k] != e["opc"].get(k) for k in ("passos", "simplify", "detalhe"))
    if b.get("zero"):
        return enfileirar(pid, pedir="geo", opc=opc, seed=secrets.randbelow(2**31))
    return enfileirar(pid, pedir="geo" if mudou or e.get("status") == "erro" else "acabar", opc=opc)

@app.delete("/api/tasks/{pid}")
def apagar(pid: str):
    if not ID.match(pid):
        raise HTTPException(404, "Project not found.")
    shutil.rmtree(p(pid), ignore_errors=True)
    return {"ok": True}

@app.get("/files/{pid}/{caminho:path}")
def arquivo(pid: str, caminho: str):
    alvo = os.path.realpath(p(pid, caminho))
    if not ID.match(pid) or not alvo.startswith(os.path.realpath(p(pid)) + os.sep) or not os.path.isfile(alvo) \
            or os.path.basename(alvo).startswith("tmp_") or alvo.endswith((".pt", ".json")):
        raise HTTPException(404, "File not found.")
    return FileResponse(alvo)

# ---------- public link (Cloudflare Quick Tunnel, no account needed) ----------
def tunel(porta):
    cf = "/kaggle/temp/cloudflared"
    if not os.path.exists(cf):
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
        os.chmod(cf, 0o755)
    pr = subprocess.Popen([cf, "tunnel", "--url", f"http://127.0.0.1:{porta}", "--no-autoupdate"],
                          stderr=subprocess.PIPE, text=True, errors="replace")
    for linha in pr.stderr:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", linha)
        if m:
            print(f"\n>>> ABRA O OPENMESH: {m.group(0)}/?k={TOKEN}\n", flush=True)
            break
    for _ in pr.stderr:
        pass

if __name__ == "__main__":
    if "--worker" in sys.argv:
        servir_worker(); sys.exit(0)
    for d in projetos():
        if ler(d).get("status") in ("fila", "gerando"):
            salvar(d, status="fila", prog=0); fila.put(d)
    iniciar()
    threading.Thread(target=tunel, args=(7860,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")