# OpenMesh

> **Status: prototype.** OpenMesh is a research prototype built to explore
> open-source image/text-to-3D generation on free cloud GPUs. It is not
> production software, has no automated test suite, and has not been validated
> end-to-end in a clean environment. Expect rough edges, long setup times and
> changes to the pinned dependencies.

OpenMesh turns a text prompt or a few photos into a 3D model you can preview in
the browser, download as GLB (colored) and STL (print-ready).

## Pipeline

```mermaid
flowchart LR
    A[Text prompt] -->|TRELLIS-text| G[Structure + mesh]
    B[1-10 photos] -->|TRELLIS-image| G
    C[Front / side / back photos] -->|Hunyuan3D-2 multi-view| H[High-res shape + texture]
    G --> R[Rust finishing: weld, repair, decimate, STL export]
    H --> R
    R --> V[Browser viewer: GLB + STL + stats]
```

- **Objects (text or photos):** Microsoft TRELLIS generates a sparse structure and
  latent appearance, then decodes a mesh and bakes a texture.
- **Characters (photos):** Tencent Hunyuan3D-2 generates a denser shape from
  front/left/back/right views, then the texture is projected from the photos onto
  the visible vertices.
- **Finishing (Rust):** a small CLI (`rust/`) merges scene nodes, welds duplicate
  vertices, drops degenerate triangles, closes holes up to 64 sides, optionally
  decimates with `meshopt`, reports open edges, and writes a millimetre-scaled,
  Z-up binary STL.

## Features

- Single-page web UI: prompt or photo upload, quality/texture/detail presets, live progress, history with search.
- Background job queue. Each GPU runs its own worker process, so two jobs can run in parallel on a dual-T4 machine.
- Regenerate the mesh, regenerate only the texture, or re-run finishing with new settings without recomputing the geometry.
- Optional backup of projects to a private Hugging Face dataset.
- Public access through a Cloudflare Quick Tunnel (no account) or ngrok, protected by a random access token.

## Repository layout

```
openmesh/
├── notebooks/openmesh_kaggle.ipynb   # Kaggle bootstrap: installs deps, builds CUDA extensions, starts the server
├── src/
│   ├── app.py          # FastAPI server, job queue, TRELLIS pipelines, tunnel
│   ├── hy_worker.py    # Character pipeline (Hunyuan3D-2) run as a subprocess per job
│   └── index.html      # Single-file front-end (model-viewer for 3D preview)
└── rust/
    ├── Cargo.toml
    └── src/main.rs     # Mesh finishing CLI: GLB -> STL + relatorio.json
```

`src/` is the reference copy of the code. The notebook writes the same files at
runtime (it is the bootstrap that also installs the environment), so keep the two
in sync when you change one of them.

## Running it (Kaggle, recommended)

Requirements: a Kaggle notebook with **GPU T4 x2** and **Internet on**.

1. Import `notebooks/openmesh_kaggle.ipynb`.
2. (Optional) In *Add-ons → Secrets*, add `HF_TOKEN` (write access) to enable the Hugging Face backup, and `NGROK_AUTHTOKEN` to use ngrok instead of Cloudflare.
3. Run the cells **in order**, interactively. Do not use *Save & Run All*.
4. When the last cell prints `>>> ABRA O OPENMESH` (open OpenMesh), open the full link. It contains the access token.

The first run downloads several GB of model weights and compiles CUDA extensions,
which takes a long time. Later runs in the same session are much faster.

## Notes on file names

A few internal artifacts keep their original Portuguese names because the
backend, the notebook and the front-end reference them: `impressao.stl` (print
STL), `relatorio.json` (mesh report), `malha.npz` (geometry cache). Renaming them
is a good first contribution.

## Limitations

- Built and tested only on Kaggle T4 GPUs. Other GPUs and CUDA versions are untested.
- The "Full" quality setting and the maximum detail preset can run out of GPU memory.
- Projects live in `/kaggle/working`. Without the Hugging Face backup they are lost when the session ends.
- The access token travels in the URL, and the tunnel URL changes on every run. Treat it as a demo link, not a secure deployment.
- Dependencies are pinned to exact versions that worked at the time of writing. Upstream changes may break the build.
- Model licenses are separate from this repository's license. Check TRELLIS and Hunyuan3D-2 terms before any commercial use.

## Credits

Built on [TRELLIS](https://github.com/microsoft/TRELLIS) (Microsoft),
[Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) (Tencent),
[model-viewer](https://modelviewer.dev/), [meshopt](https://github.com/gwihlidal/meshopt-rs)
and [gltf](https://github.com/gltf-rs/gltf).

## License

MIT. See [LICENSE](LICENSE).

## Author

Arthur Miyazaki - arthurmiyazaki@blackvoid.dev
