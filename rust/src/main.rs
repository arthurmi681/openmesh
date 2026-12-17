//! Mesh finishing (replaces Blender): GLB -> print-ready STL + report.
//! usage: malha3d input.glb output_dir mm face_limit repair(0|1)
use std::collections::HashMap;
use std::{env, fs, io::Write};

type M = [[f32; 4]; 4];
const ID: M = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]];

fn mul(a: &M, b: &M) -> M {
    let mut r = [[0f32; 4]; 4];
    for c in 0..4 {
        for l in 0..4 {
            r[c][l] = (0..4).map(|k| a[k][l] * b[c][k]).sum();
        }
    }
    r
}

fn apply(m: &M, v: [f32; 3]) -> [f32; 3] {
    let f = |i: usize| m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2] + m[3][i];
    [f(0), f(1), f(2)]
}

fn erro<T>(msg: &str) -> Result<T, Box<dyn std::error::Error>> {
    Err(msg.into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = env::args().collect();
    if a.len() < 6 {
        return erro("usage: malha3d input.glb dir mm faces repair");
    }
    let (mm, alvo, reparar) = (a[3].parse::<f32>()?, a[4].parse::<usize>()?, a[5] == "1");
    fs::create_dir_all(&a[2])?;
    let bytes = fs::read(&a[1])?;
    let g = gltf::Gltf::from_slice(&bytes)?;
    let Some(blob) = g.blob.as_deref() else { return erro("GLB has no binary data") };

    // 1. merges all meshes in the scene, applying node transforms
    let (mut pos, mut idx): (Vec<[f32; 3]>, Vec<u32>) = (vec![], vec![]);
    let Some(cena) = g.default_scene().or_else(|| g.scenes().next()) else { return erro("GLB has no scene") };
    let mut pilha: Vec<(gltf::Node, M)> = cena.nodes().map(|n| (n, ID)).collect();
    while let Some((n, pai)) = pilha.pop() {
        let m = mul(&pai, &n.transform().matrix());
        if let Some(mesh) = n.mesh() {
            for p in mesh.primitives() {
                if p.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let r = p.reader(|_| Some(blob));
                let Some(ps) = r.read_positions() else { continue };
                let base = pos.len() as u32;
                pos.extend(ps.map(|v| apply(&m, v)));
                match r.read_indices() {
                    Some(i) => idx.extend(i.into_u32().map(|x| x + base)),
                    None => idx.extend(base..pos.len() as u32),
                }
            }
        }
        for c in n.children() {
            pilha.push((c, m));
        }
    }
    if idx.len() < 3 {
        return erro("the GLB has no triangles");
    }

    // 2. welds identical vertices (1e-5), removes degenerate triangles
    let mut mapa: HashMap<[i64; 3], u32> = HashMap::new();
    let mut v: Vec<[f32; 3]> = vec![];
    let novo: Vec<u32> = pos
        .iter()
        .map(|p| {
            let k = [(p[0] * 1e5).round() as i64, (p[1] * 1e5).round() as i64, (p[2] * 1e5).round() as i64];
            *mapa.entry(k).or_insert_with(|| {
                v.push(*p);
                (v.len() - 1) as u32
            })
        })
        .collect();
    let mut tri: Vec<u32> = vec![];
    for t in idx.chunks_exact(3) {
        let (x, y, z) = (novo[t[0] as usize], novo[t[1] as usize], novo[t[2] as usize]);
        if x != y && y != z && x != z {
            tri.extend([x, y, z]);
        }
    }

    // 3. closes small holes (up to 64 sides) with a fan from the centroid
    if reparar {
        let dir: std::collections::HashSet<(u32, u32)> =
            tri.chunks_exact(3).flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).collect();
        let mut prox: HashMap<u32, u32> = HashMap::new();
        for &(x, y) in &dir {
            if !dir.contains(&(y, x)) {
                prox.insert(x, y);
            }
        }
        let mut usado = std::collections::HashSet::new();
        let inicios: Vec<u32> = prox.keys().copied().collect();
        for s in inicios {
            if usado.contains(&s) {
                continue;
            }
            let (mut laco, mut at) = (vec![s], s);
            while let Some(&n) = prox.get(&at) {
                if n == s || laco.len() > 64 || usado.contains(&n) {
                    break;
                }
                laco.push(n);
                at = n;
            }
            laco.iter().for_each(|x| {
                usado.insert(*x);
            });
            if laco.len() < 3 || prox.get(&at) != Some(&s) || laco.len() > 64 {
                continue;
            }
            let n = laco.len() as f32;
            let c = laco.iter().fold([0f32; 3], |s, &i| {
                let p = v[i as usize];
                [s[0] + p[0] / n, s[1] + p[1] / n, s[2] + p[2] / n]
            });
            v.push(c);
            let ci = (v.len() - 1) as u32;
            for i in 0..laco.len() {
                tri.extend([laco[(i + 1) % laco.len()], laco[i], ci]);
            }
        }
    }

    // 4. optional decimation (0 = keep all faces)
    if alvo > 0 && alvo * 3 < tri.len() {
        let bytes = meshopt::typed_to_bytes(&v);
        let ad = meshopt::VertexDataAdapter::new(bytes, 12, 0)?;
        tri = meshopt::simplify(&tri, &ad, alvo * 3, 1.0, meshopt::SimplifyOptions::None, None);
    }

    // 5. report: edges that do not belong to exactly 2 faces
    let mut arestas: HashMap<(u32, u32), u8> = HashMap::new();
    for t in tri.chunks_exact(3) {
        for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *arestas.entry((x.min(y), x.max(y))).or_insert(0) += 1;
        }
    }
    let abertas = arestas.values().filter(|&&c| c != 2).count();

    // 6. binary STL in mm, Z up (glTF is Y-up), resting on z=0
    let rot: Vec<[f32; 3]> = v.iter().map(|p| [p[0], -p[2], p[1]]).collect();
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &rot {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let maior = (0..3).map(|i| hi[i] - lo[i]).fold(0f32, f32::max).max(1e-9);
    let k = mm / maior;
    let esc = |p: &[f32; 3]| [p[0] * k, p[1] * k, (p[2] - lo[2]) * k];
    let mut stl = vec![0u8; 80];
    stl.extend(((tri.len() / 3) as u32).to_le_bytes());
    for t in tri.chunks_exact(3) {
        let (p, q, r) = (esc(&rot[t[0] as usize]), esc(&rot[t[1] as usize]), esc(&rot[t[2] as usize]));
        let (u, w) = ([q[0] - p[0], q[1] - p[1], q[2] - p[2]], [r[0] - p[0], r[1] - p[1], r[2] - p[2]]);
        let mut nrm = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt().max(1e-12);
        nrm.iter_mut().for_each(|x| *x /= l);
        for f in nrm.iter().chain(&p).chain(&q).chain(&r) {
            stl.extend(f.to_le_bytes());
        }
        stl.extend([0u8, 0]);
    }
    fs::write(format!("{}/impressao.stl", a[2]), stl)?;
    fs::copy(&a[1], format!("{}/modelo.glb", a[2]))?; // the colored GLB is kept intact
    let rel = format!("{{\"faces\": {}, \"vertices\": {}, \"arestas_abertas\": {}, \"tamanho_mm\": {}}}", tri.len() / 3, v.len(), abertas, mm);
    fs::File::create(format!("{}/relatorio.json", a[2]))?.write_all(rel.as_bytes())?;
    println!("RUST OK {rel}");
    Ok(())
}
