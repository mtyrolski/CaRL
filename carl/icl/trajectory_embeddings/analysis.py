"""Shared PCA and descriptive trajectory diagnostics for supplied model embeddings."""
from __future__ import annotations

import csv
import hashlib
import json
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1]
    ends = np.r_[starts[1:], len(values)]
    result: np.ndarray = np.empty(len(values), dtype=float)
    for start, end in zip(starts, ends):
        result[order[start:end]] = (start + end - 1) / 2
    return result


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.ptp(a) <= 1e-12 or np.ptp(b) <= 1e-12:
        return None
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if len(values) else None


def _rng(seed: int, key: tuple[str, ...]) -> np.random.Generator:
    digest = hashlib.sha256(json.dumps(key).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([seed, int.from_bytes(digest[:8], "little")]))


def _pairs(n: int, limit: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uniform unordered pairs without constructing an N-by-N pair table."""
    total = n * (n - 1) // 2
    ranks = np.sort(rng.choice(total, min(limit, total), replace=False))
    i = np.floor((2 * n - 1 - np.sqrt((2 * n - 1) ** 2 - 8.0 * ranks)) / 2).astype(int)
    start = i * (2 * n - i - 1) // 2
    i -= start > ranks
    return i, (ranks - i * (2 * n - i - 1) // 2 + i + 1).astype(int)


def _pca(unit: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, ...]:
    """Fit once to the complete comparable population, never separately by facet."""
    d = unit.shape[1]
    mean = unit[valid].mean(axis=0) if valid.any() else np.zeros(d)
    components, variance, ratio = np.zeros((2, d)), np.zeros(2), np.zeros(2)
    coordinates = np.full((len(unit), 2), np.nan)
    centred = unit[valid] - mean
    if len(centred) > 1 and np.linalg.norm(centred) > 1e-12:
        _, singular, vectors = np.linalg.svd(centred, full_matrices=False)
        k = min(2, len(singular))
        components[:k] = vectors[:k]
        for component in components[:k]:
            component *= 1 if component[np.argmax(np.abs(component))] >= 0 else -1
        variance[:k] = singular[:k] ** 2 / (len(centred) - 1)
        ratio[:k] = singular[:k] ** 2 / np.sum(singular ** 2)
    coordinates[valid] = centred @ components.T
    return mean, components, variance, ratio, coordinates


def _neighbours(unit: np.ndarray, steps: np.ndarray, positions: np.ndarray) -> dict:
    if len(unit) < 2:
        return {"adjacent_fraction": None, "mean_step_gap": None, "tie_fraction": None}
    adjacent, gaps, tied = [], [], []
    for start in range(0, len(unit), 256):
        stop = min(start + 256, len(unit))
        similarities = np.clip(unit[start:stop] @ unit.T, -1, 1)
        similarities[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        nearest = np.isclose(similarities, similarities.max(axis=1, keepdims=True), rtol=0, atol=1e-8)
        counts = nearest.sum(axis=1)
        neighbours = np.abs(positions[start:stop, None] - positions) == 1
        adjacent.extend(((nearest & neighbours).sum(axis=1) / counts).tolist())
        gaps.extend((np.sum(nearest * np.abs(steps[start:stop, None] - steps), axis=1) / counts).tolist())
        tied.extend((counts > 1).tolist())
    return {"adjacent_fraction": float(np.mean(adjacent)), "mean_step_gap": float(np.mean(gaps)), "tie_fraction": float(np.mean(tied))}


def _temporal(unit: np.ndarray, steps: np.ndarray, positions: np.ndarray, rng: np.random.Generator, max_pairs: int) -> dict:
    n = len(unit)
    a, b = _pairs(n, max_pairs, rng) if n > 1 else (np.array([], dtype=int),) * 2
    lag = steps[b] - steps[a]
    similarities = np.clip(np.sum(unit[a] * unit[b], axis=1), -1, 1)
    distant = (positions[b] - positions[a] > 1) & (lag >= max(1.0, np.ptp(steps) / 4)) if n else np.array([], dtype=bool)
    adjacent = np.diff(positions) == 1
    adjacent_cos = np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1, 1)[adjacent]
    permutation = rng.permutation(n)
    shuffled = unit[permutation]
    shuffled_cos = np.clip(np.sum(shuffled[a] * shuffled[b], axis=1), -1, 1)
    shuffled_adjacent = np.clip(np.sum(shuffled[:-1] * shuffled[1:], axis=1), -1, 1)[adjacent]
    return {
        "pair_count": len(a), "adjacent_pair_count": len(adjacent_cos), "distant_pair_count": int(distant.sum()),
        "adjacent_cosine_mean": _mean(adjacent_cos), "distant_cosine_mean": _mean(similarities[distant]),
        "lag_distance_spearman": _spearman(lag, 1 - similarities),
        "near_identical_adjacent_fraction": _mean((adjacent_cos >= 1 - 1e-6).astype(float)),
        "nearest_neighbour": _neighbours(unit, steps, positions),
        "shuffled_order": {
            "adjacent_cosine_mean": _mean(shuffled_adjacent), "lag_distance_spearman": _spearman(lag, 1 - shuffled_cos),
            "nearest_neighbour": _neighbours(shuffled, steps, positions),
        },
    }


def _instruction(row: dict) -> str:
    value = row.get("instruction") or row.get("instruction_text") or ""
    return " ".join(value.casefold().split()) if isinstance(value, str) else ""


def _alignment(unit: np.ndarray, rows: list[dict], valid: np.ndarray, seed: int, max_pairs: int) -> list[dict]:
    texts: dict[tuple[str, str, float], int] = {}
    identities: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    images: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        if not valid[i]:
            continue
        if row["condition"] == "instruction_text" and _instruction(row):
            texts[(row["domain"], row["trajectory_id"], row["step"])] = i
            identities[row["domain"]][_instruction(row)].append(i)
        if row["modality"] == "image":
            images[(row["domain"], row["condition"])].append(i)
    result = []
    for key, indices in sorted(images.items()):
        rng = _rng(seed, ("alignment", *key))
        indices = sorted(indices, key=lambda i: (rows[i]["trajectory_id"], rows[i]["step"], rows[i]["record_id"]))
        if len(indices) > max_pairs:
            indices = [indices[i] for i in np.sort(rng.choice(len(indices), max_pairs, replace=False))]
        aligned, mismatched = [], []
        for i in indices:
            row = rows[i]
            j = texts.get((row["domain"], row["trajectory_id"], row["step"]))
            if j is None:
                continue
            alternatives = sorted(x for x in identities[key[0]] if x != _instruction(rows[j]))
            if not alternatives:
                continue
            group = identities[key[0]][alternatives[int(rng.integers(len(alternatives)))]]
            negative = int(rng.choice(group))
            aligned.append(float(np.clip(unit[i] @ unit[j], -1, 1)))
            mismatched.append(float(np.clip(unit[i] @ unit[negative], -1, 1)))
        result.append({
            "domain": key[0], "image_condition": key[1], "pair_count": len(aligned),
            "image_candidates": len(indices), "excluded_pairs": len(indices) - len(aligned),
            "distinct_instruction_groups": len(identities[key[0]]),
            "aligned_cosine_mean": _mean(np.array(aligned)), "shuffled_cosine_mean": _mean(np.array(mismatched)),
            "paired_cosine_gap": _mean(np.array(aligned) - np.array(mismatched)),
            "note": "Same-domain negatives sampled uniformly over different normalised instruction texts. Undefined when no non-identical instructions exist.",
        })
    return result


def _plot(coordinates: np.ndarray, rows: list[dict], groups: list[dict], ratio: np.ndarray, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    facets = sorted({(g["domain"], g["condition"], g["modality"]) for g in groups})
    columns = min(3, len(facets))
    fig, axes = plt.subplots(
        (len(facets) + columns - 1) // columns, columns,
        figsize=(5 * columns, 4.4 * ((len(facets) + columns - 1) // columns)),
        squeeze=False, sharex=True, sharey=True, layout="constrained",
    )
    for ax, facet in zip(axes.flat, facets):
        for group in groups:
            if (group["domain"], group["condition"], group["modality"]) != facet:
                continue
            indices = group["indices"]
            points = coordinates[indices]
            steps = np.array([rows[i]["step"] for i in indices])
            colours = (steps - steps.min()) / max(float(np.ptp(steps)), 1.0)
            valid = np.isfinite(points).all(axis=1)
            if not group["duplicate_steps"] and len(points) > 1:
                segments = np.stack((points[:-1], points[1:]), axis=1)
                lines = LineCollection(segments.tolist(), cmap="viridis", norm=plt.Normalize(0, 1), linewidths=0.8, alpha=0.55)
                lines.set_array((colours[:-1] + colours[1:]) / 2)
                ax.add_collection(lines)
            ax.scatter(points[valid, 0], points[valid, 1], c=colours[valid], cmap="viridis", vmin=0, vmax=1, s=12)
        ax.set_title(textwrap.fill(f"{facet[0]} · {facet[1]}", 45) + "\n" + facet[2], fontsize=9)
        ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
        ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
        ax.grid(alpha=0.15)
    finite = coordinates[np.isfinite(coordinates).all(axis=1)]
    lower, upper = (finite.min(axis=0), finite.max(axis=0)) if len(finite) else (np.zeros(2), np.zeros(2))
    centre, radius = (upper + lower) / 2, max(float(np.max(upper - lower)) * 0.56, 0.02)
    for ax in axes.flat:
        ax.set_xlim(centre[0] - radius, centre[0] + radius)
        ax.set_ylim(centre[1] - radius, centre[1] + radius)
        ax.set_aspect("equal", adjustable="box")
    for ax in list(axes.flat)[len(facets):]:
        ax.set_visible(False)
    fig.suptitle("One pooled PCA basis · trajectory paths never cross groups", fontsize=13)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="viridis"), ax=list(axes.flat)[:len(facets)], label="Relative time within each trajectory", shrink=0.65)
    fig.savefig(output_dir / "trajectories.png", dpi=160, bbox_inches="tight")
    fig.savefig(output_dir / "trajectories.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def _html(coordinates: np.ndarray, rows: list[dict], groups: list[dict], summary: dict) -> str:
    points = []
    for i, row in enumerate(rows):
        if np.isfinite(coordinates[i]).all():
            points.append({**{k: row[k] for k in ("record_id", "domain", "trajectory_id", "step", "condition", "modality")},
                           "index": i, "x": float(coordinates[i, 0]), "y": float(coordinates[i, 1]),
                           "instruction": row.get("instruction"), "input_text": row.get("input_text"),
                           "shuffled_instruction": row.get("shuffled_instruction"), "shuffled_source_record_id": row.get("shuffled_source_record_id"),
                           "observation": str(row.get("observation_text", row.get("observation", "")))[:3000]})
    paths = [{k: g[k] for k in ("domain", "condition", "modality", "trajectory_id", "indices", "duplicate_steps")} for g in groups]
    data = json.dumps({"points": points, "paths": paths, "summary": summary}, allow_nan=False).replace("<", "\\u003c")
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trajectory embedding diagnostics</title><style>
body{font:15px system-ui;margin:0;background:#f4f6fa;color:#17233a}main{max-width:1450px;margin:auto;padding:26px}
h1{font-size:27px;margin:0 0 8px}p{line-height:1.55}.bar{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin:20px 0}
select{padding:7px;max-width:310px}#facets{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}
.panel,details,pre{background:white;border:1px solid #dfe5ef;border-radius:10px;padding:12px}.panel h2{font-size:14px;margin:4px 0}
svg{width:100%;height:auto}.axis{stroke:#dbe2ed;stroke-width:1}circle{cursor:pointer}circle:hover,circle:focus{stroke:#111;stroke-width:3}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:380px;overflow:auto}summary{cursor:pointer}label{font-size:13px}
</style><main><h1>Trajectory embedding diagnostics</h1>
<p>All panels use one pooled, centred PCA basis and the same axes. Colour denotes relative time within each trajectory.
Cosine diagnostics use the original normalised embeddings. Visual proximity alone does not establish semantic alignment or planning usefulness.</p>
<div class="bar"><label>Domain <select id="domain"></select></label><label>Condition <select id="condition"></select></label>
<label>Trajectory <select id="trajectory"></select></label><label><input id="lines" type="checkbox" checked> Trajectory paths</label></div>
<p id="count"></p><div id="facets"></div><h2>Selected observation</h2><pre id="detail">Select a point (or focus it and press Enter).</pre>
<details><summary>Quantitative diagnostics and caveats</summary><pre id="metrics"></pre></details>
<script id="embedding-data" type="application/json">""" + data + """</script><script>
const data=JSON.parse(document.getElementById('embedding-data').textContent), ns='http://www.w3.org/2000/svg';
const byIndex=new Map(data.points.map(p=>[p.index,p]));
function node(tag,attrs={},text=''){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);e.textContent=text;return e;}
function options(id,values){const e=document.getElementById(id);e.add(new Option('All',''));for(const v of [...new Set(values)].sort())e.add(new Option(v,v));e.addEventListener('change',draw);}
options('domain',data.points.map(p=>p.domain));options('condition',data.points.map(p=>p.condition));options('trajectory',data.points.map(p=>p.trajectory_id));
document.getElementById('lines').addEventListener('change',draw);document.getElementById('metrics').textContent=JSON.stringify(data.summary,null,2);
const lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];
for(const p of data.points){lo[0]=Math.min(lo[0],p.x);lo[1]=Math.min(lo[1],p.y);hi[0]=Math.max(hi[0],p.x);hi[1]=Math.max(hi[1],p.y);}
if(!data.points.length){lo.fill(0);hi.fill(0);}
const span=Math.max(hi[0]-lo[0],hi[1]-lo[1],.04)*1.12,cx=(hi[0]+lo[0])/2,cy=(hi[1]+lo[1])/2;
const X=x=>190+150*(x-cx)/(span/2),Y=y=>175-150*(y-cy)/(span/2);
function colour(t){const colours=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
 const u=Math.max(0,Math.min(1,t))*4,i=Math.min(3,Math.floor(u)),f=u-i;
 return 'rgb('+colours[i].map((c,k)=>Math.round(c*(1-f)+colours[i+1][k]*f)).join(',')+')';}
function show(p){document.getElementById('detail').textContent=JSON.stringify(p,null,2);}
function draw(){
 const filters=['domain','condition','trajectory'].map(id=>document.getElementById(id).value);
 const selected=data.paths.filter(g=>(!filters[0]||g.domain===filters[0])&&(!filters[1]||g.condition===filters[1])&&(!filters[2]||g.trajectory_id===filters[2]));
 const panels=new Map(),root=document.getElementById('facets');root.replaceChildren();let count=0;
 for(const g of selected){const key=JSON.stringify([g.domain,g.condition,g.modality]);let svg=panels.get(key);
  if(!svg){const panel=document.createElement('section');panel.className='panel';const h=document.createElement('h2');
   h.textContent=g.domain+' · '+g.condition+' · '+g.modality;panel.append(h);
   svg=node('svg',{viewBox:'0 0 380 380',role:'img','aria-label':h.textContent});
   svg.append(node('line',{x1:35,y1:330,x2:345,y2:330,class:'axis'}),node('line',{x1:35,y1:20,x2:35,y2:330,class:'axis'}));
   for(const q of [-1,0,1]){
    const x=cx+q*span/2,y=cy+q*span/2;
    svg.append(node('text',{x:X(x),y:346,'font-size':9,'text-anchor':'middle'},x.toFixed(2)));
    svg.append(node('text',{x:30,y:Y(y)+3,'font-size':9,'text-anchor':'end'},y.toFixed(2)));
   }
   svg.append(node('text',{x:175,y:370,'font-size':11},'PC1'),node('text',{x:2,y:14,'font-size':11},'PC2'));
   panel.append(svg);root.append(panel);panels.set(key,svg);}
  const valid=g.indices.map(i=>byIndex.get(i)).filter(Boolean);if(!valid.length)continue;
  const first=valid[0].step,last=valid[valid.length-1].step,t=p=>(p.step-first)/Math.max(last-first,1);
  if(document.getElementById('lines').checked&&!g.duplicate_steps)for(let k=1;k<g.indices.length;k++){
   const a=byIndex.get(g.indices[k-1]),b=byIndex.get(g.indices[k]);if(a&&b)svg.append(node('line',{x1:X(a.x),y1:Y(a.y),x2:X(b.x),y2:Y(b.y),stroke:colour((t(a)+t(b))/2),'stroke-width':1,opacity:.5}));}
  for(const p of valid){count++;const c=node('circle',{cx:X(p.x),cy:Y(p.y),r:3.4,fill:colour(t(p)),tabindex:0,role:'button','aria-label':p.trajectory_id+' step '+p.step});
   c.append(node('title',{},p.record_id+' | step '+p.step));c.addEventListener('click',()=>show(p));
   c.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show(p);}});svg.append(c);}
 }
 document.getElementById('count').textContent=count+' vectors · '+selected.length+' trajectory groups · common axes · early purple → late yellow';
}draw();
</script></main></html>"""


def analyse_embeddings(embeddings: np.ndarray, rows: list[dict], output_dir: Path, seed: int = 0, max_pairs: int = 20000) -> dict:
    """Analyse comparable shared-space vectors; max_pairs caps pairs per group.

    PCA is fitted to pooled unit vectors. Zero vectors are excluded, with NaN
    coordinates in the NPZ and blank CSV cells. No embeddings are synthesised.
    """
    values = np.asarray(embeddings, dtype=float)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1] or len(rows) != len(values):
        raise ValueError("Expected a non-empty [N,D] array and exactly N metadata rows")
    if not np.isfinite(values).all() or max_pairs < 1 or seed < 0:
        raise ValueError("Embeddings must be finite; max_pairs positive and seed non-negative")
    required = ("record_id", "domain", "trajectory_id", "step", "condition", "modality")
    cleaned = []
    for row in rows:
        if any(k not in row or row[k] is None for k in required):
            raise ValueError(f"Every metadata row requires {required}")
        record = dict(row)
        for field in required:
            record[field] = float(row[field]) if field == "step" else str(row[field])
        if not np.isfinite(record["step"]):
            raise ValueError("Trajectory steps must be finite")
        cleaned.append(record)
    rows = cleaned
    norms = np.linalg.norm(values, axis=1)
    valid = norms > 1e-12
    unit = np.divide(values, norms[:, None], out=np.zeros_like(values), where=valid[:, None])
    mean, components, variance, ratio, coordinates = _pca(unit, valid)
    grouped: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[(row["domain"], row["condition"], row["modality"], row["trajectory_id"])].append(i)
    groups: list[dict] = []
    warnings: list[str] = []
    if not valid.all():
        warnings.append(f"{int((~valid).sum())} zero vectors excluded from PCA and cosine diagnostics.")
    if not variance.any():
        warnings.append("PCA variance is undefined or zero: fewer than two valid vectors or constant pooled embeddings.")
    for key, indices in sorted(grouped.items()):
        indices.sort(key=lambda i: (rows[i]["step"], rows[i]["record_id"]))
        all_steps = np.array([rows[i]["step"] for i in indices])
        positions = np.flatnonzero(valid[indices])
        included = np.array(indices)[positions]
        duplicate_steps = len(all_steps) - len(np.unique(all_steps))
        group: dict = dict(zip(("domain", "condition", "modality", "trajectory_id"), key))
        group.update(indices=indices, n_records=len(indices), valid_vectors=len(included), duplicate_steps=duplicate_steps)
        if duplicate_steps:
            group["diagnostics"] = None
            warnings.append(f"{key}: repeated step values; temporal ordering diagnostics and paths omitted.")
        else:
            group["diagnostics"] = _temporal(unit[included], all_steps[positions], positions, _rng(seed, key), max_pairs)
            if len(included) < 4:
                warnings.append(f"{key}: fewer than four valid observations; temporal diagnostics are limited.")
            if (group["diagnostics"]["near_identical_adjacent_fraction"] or 0) > 0.25:
                warnings.append(f"{key}: many near-identical adjacent embeddings; inspect repeated frames or constant text.")
        groups.append(group)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "pca.npz", mean=mean, components=components, explained_variance=variance,
                        explained_variance_ratio=ratio, coordinates=coordinates, valid_mask=valid)
    with (output_dir / "coordinates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*required, "valid_vector", "pc1", "pc2"])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**{k: row[k] for k in required}, "valid_vector": bool(valid[i]),
                             "pc1": float(coordinates[i, 0]) if valid[i] else "", "pc2": float(coordinates[i, 1]) if valid[i] else ""})
    notes = [
        "One pooled PCA of centred L2-normalised embeddings; display geometry is not evidence of semantic alignment or planning utility.",
        "Pooled principal components can be dominated by domain or condition mean offsets; trajectory shape should be assessed with the original-space diagnostics.",
        "All cosine metrics use the original normalised D-dimensional vectors, within domain/condition/modality/trajectory groups.",
        "Adjacent means consecutive recorded observations, not necessarily consecutive native ticks. Distant pairs have at least two recorded positions "
        "and at least a quarter of the observed step span (minimum one step).",
        "Spearman uses average ranks; fewer than three pairs or constant inputs produce null. No significance test is claimed.",
        "Pairs from the same trajectory are dependent observations, not independent experimental replicates. Near-identical adjacent means cosine at least 1 minus 1e-6.",
        "Nearest-neighbour continuity excludes self and averages over all cosine ties; a value of one is trivial with two observations.",
        "max_pairs caps sampled correlation pairs per group. Nearest-neighbour diagnostics inspect all within-group vectors and have quadratic compute cost; bound large archives upstream.",
        "Shuffled temporal order is one seeded permutation of embeddings over the same steps, a descriptive control rather than a p-value.",
        "Shared model-space comparability and data provenance must be established by the upstream experiment manifest.",
    ]
    summary: dict = {"n_records": len(rows), "embedding_dim": values.shape[1], "valid_vectors": int(valid.sum()),
               "seed": seed, "max_pairs": max_pairs,
               "pca": {"basis": "pooled_centred_unit_vectors", "defined": bool(variance.any()), "n_fitted": int(valid.sum()),
                       "explained_variance": variance.tolist(), "explained_variance_ratio": ratio.tolist()},
               "temporal_groups": groups, "alignment": _alignment(unit, rows, valid, seed, max_pairs), "warnings": warnings, "notes": notes,
               "artifacts": {name: name for name in ("pca.npz", "coordinates.csv", "metrics.json", "report.md", "trajectories.png", "trajectories.svg", "index.html")}}
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    report = ["# Trajectory embedding diagnostics", "", f"{len(rows)} supplied vectors; {int(valid.sum())} valid; dimension {values.shape[1]}.", "",
              f"Pooled PCA explained variance: PC1 {ratio[0]:.2%}, PC2 {ratio[1]:.2%}, combined {ratio.sum():.2%}.", "",
              *["- " + note for note in notes], "", "## Temporal results", "",
              "| Domain / condition / trajectory | N | Adjacent cosine | Distant cosine | Lag–distance rho | Shuffled rho | NN continuity |", "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "undefined" if x is None else f"{x:.4f}"
    for g in groups:
        d: dict = g["diagnostics"] or {}
        label = " / ".join(g[k].replace("|", "/").replace("\n", " ") for k in ("domain", "condition", "trajectory_id"))
        report.append(
            f"| {label} | {g['valid_vectors']} | {fmt(d.get('adjacent_cosine_mean'))} | {fmt(d.get('distant_cosine_mean'))} | "
            f"{fmt(d.get('lag_distance_spearman'))} | {fmt(d.get('shuffled_order', {}).get('lag_distance_spearman'))} | "
            f"{fmt(d.get('nearest_neighbour', {}).get('adjacent_fraction'))} |"
        )
    report.extend(["", "## Image–instruction comparison", "",
                   "Negatives use different instruction-text groups within the same domain. Repeated generic instructions cannot provide valid mismatched-text controls.", "",
                   "| Domain / image condition | Pairs | Aligned cosine | Shuffled cosine | Gap | Distinct instructions |",
                   "|---|---:|---:|---:|---:|---:|"])
    for alignment in summary["alignment"]:
        label = " / ".join(str(alignment[k]).replace("|", "/").replace("\n", " ") for k in ("domain", "image_condition"))
        report.append(
            f"| {label} | {alignment['pair_count']} | {fmt(alignment['aligned_cosine_mean'])} | "
            f"{fmt(alignment['shuffled_cosine_mean'])} | {fmt(alignment['paired_cosine_gap'])} | {alignment['distinct_instruction_groups']} |"
        )
    if not summary["alignment"]:
        report.append("\nNo raw-image conditions with compatible instruction-text rows were supplied.")
    report.extend(["", "## Warnings", "", *["- " + w for w in warnings]])
    (output_dir / "report.md").write_text("\n".join(report) + "\n")
    _plot(coordinates, rows, groups, ratio, output_dir)
    (output_dir / "index.html").write_text(_html(coordinates, rows, groups, summary))
    return summary
