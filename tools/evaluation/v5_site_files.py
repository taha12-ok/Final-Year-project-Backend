# MedAI: files the website needs for the v5 fracture and kidney models.
# Run on Kaggle (CPU, internet on) in one cell, with the output of the "MedAI Retraining v5" notebook and its image
# datasets as inputs. Writes medai_site_files.zip: int8 models, CAM weights, metrics, temperatures, scan check, test report.
# Uses the int8 files exactly as the backend does. Nothing is trained except the small scan-type check.
import os, sys, json, glob, random, shutil, subprocess, time, warnings, zipfile
warnings.filterwarnings("ignore", category=FutureWarning)
from multiprocessing import Pool
E = os.environ.get
IN, WORK, TMP = E("MEDAI_INPUT_ROOT", "/kaggle/input"), E("MEDAI_WORK", "/kaggle/working"), E("MEDAI_TMP", "/tmp/medai")
LIMIT = int(E("MEDAI_LIMIT", "0"))      # 0 = all images
if not LIMIT: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime==1.24.4", "onnx==1.20.1"], check=True)
import numpy as np, onnx, onnxruntime as ort
from PIL import Image, ImageFile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
ImageFile.LOAD_TRUNCATED_IMAGES = True
OUT = f"{WORK}/site"; os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
V5 = E("MEDAI_V5") or next(a for a, _, fs in os.walk(IN) if os.path.basename(a) == "medai_v5" and "kidney_model_int8.onnx" in fs)
TASKS = {"fracture": (384, ["Fractured", "Not Fractured"]), "kidney": (224, ["Cyst", "Normal", "Stone", "Tumor"])}
if LIMIT: TASKS["fracture"] = (224, TASKS["fracture"][1])
OWN = {"fracture": "bone", "kidney": "kidney"}
TYPES = ["bone", "brain", "kidney", "chest", "fundus", "mammo", "skin"]
print("v5 from", V5, "| ort", ort.__version__, flush=True)

def clone(repo, d, paths=None):
    """Whole repository, or only the listed files."""
    if os.path.isdir(d): return d
    subprocess.run(["git", "clone", "-q", "--depth", "1"] + (["--filter=blob:none", "--no-checkout"] if paths else []) + [f"https://github.com/{repo}", d], check=True)
    if paths:
        esc = lambda p: "/" + "".join("\\" + c if c in "\\*?[]!# " else c for c in p)
        subprocess.run(["git", "-C", d, "sparse-checkout", "set", "--no-cone", "--stdin"], input="\n".join(map(esc, paths)), text=True, check=True)
        subprocess.run(["git", "-C", d, "checkout", "-q"], check=True)      # one batch download
    return d
for repo in ("marvY-O/FracAtlas", "yildirimozal/Kidney_stone_detection"): clone(repo, f"{TMP}/{repo.split('/')[1]}")   # same paths as in the v5 split files
sel = json.load(open(clone("taha12-ok/Final-Year-project-Backend", f"{TMP}/be_sel", ["tools/scan_check/selected_images.json"]) + "/tools/scan_check/selected_images.json"))

# ── The backend's own preprocessing and the last conv map as an extra output ──
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
def prep(p, size):
    with Image.open(p) as im:
        if im.mode.startswith("I") or im.mode == "F":      # GRAZPEDWRI-DX is 16-bit; same conversion as in v5 training
            a = np.asarray(im, np.float32); lo, hi = np.percentile(a[::4, ::4], [0.5, 99.5]); im = Image.fromarray(np.uint8(np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255))
        im = im.convert("RGB").convert("L").convert("RGB").resize((size, size), Image.BILINEAR)
    return np.ascontiguousarray((((np.asarray(im, np.float32) / 255) - MEAN) / STD).transpose(2, 0, 1)[None])
def with_map(t):
    m = onnx.load(f"{V5}/{t}_model_int8.onnx"); v = onnx.ValueInfoProto()
    v.name = next(n for n in m.graph.node if n.op_type in ("GlobalAveragePool", "AveragePool")).input[0]; m.graph.output.append(v); onnx.save(m, f"{TMP}/{t}_map.onnx")
S = {}
def one(job):
    """-> (3-view or plain logits, pooled features) or None if the file cannot be read."""
    t, p, tta = job
    if t not in S:
        so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1; S[t] = ort.InferenceSession(f"{TMP}/{t}_map.onnx", so, providers=["CPUExecutionProvider"])
    try: x = prep(p, TASKS[t][0])
    except Exception: return None
    views = [x, x[:, :, :, ::-1], x[:, :, ::-1, ::-1]] if tta else [x]; z = []
    for k, v in enumerate(views):
        o = S[t].run(None, {"input": np.ascontiguousarray(v)}); z.append(o[0][0].astype(np.float64))
        if k == 0: f = o[-1][0].mean((1, 2)).astype(np.float32)
    return np.mean(z, 0), f
def run(t, paths, tta):
    t0 = time.time()
    with Pool(os.cpu_count()) as pool: r = pool.map(one, [(t, p, tta) for p in paths], chunksize=8)
    print(f"{t}: {len(paths)} images, {sum(x is None for x in r)} unreadable, {time.time()-t0:.0f}s", flush=True); return r
def soft(z, T=1.0): z = z / T; e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def ece(z, y, T):
    p = soft(z, T); c, ok = p.max(1), p.argmax(1) == y; b = np.minimum((c * 15).astype(int), 14)
    return float(sum(abs(ok[b == k].mean() - c[b == k].mean()) * (b == k).mean() for k in range(15) if (b == k).any()))

# ── Scan-type images: the same list and split as tools/scan_check ──
KIND = {"fr": "bone", "fa": "bone", "br": "brain", "kd": "kidney", "ch": "chest", "fu": "fundus", "mm": "mammo", "sk": "skin"}
rows, rnd = [], random.Random(1)
for d, items in sel.items():
    base = clone(d.replace("_", "/", 1), f"{TMP}/scan/{d}", [p for p, _ in items])
    for p, tag in items: rows.append((f"{base}/{p}", KIND[tag.split("_")[0]], "train" if tag.endswith("_tr") else "test" if tag.endswith("_te") else "train" if rnd.random() < 0.67 else "test"))
if LIMIT: rows = rows[::5]
print("scan-type images:", len(rows), "missing:", sum(not os.path.exists(r[0]) for r in rows), flush=True)

res, npz = json.load(open(f"{V5}/results.json")) if os.path.exists(f"{V5}/results.json") else {}, {}
temp, rep = {}, {}
for t, (size, cls) in TASKS.items():
    with_map(t); R = rep[t] = {}
    sp = [l.rstrip("\n").split("\t") for l in open(f"{V5}/{t}_splits.tsv")]; sp = [r for r in sp if r[0] != "train"]
    if LIMIT: random.Random(0).shuffle(sp); sp = sp[:LIMIT]
    got = run(t, [r[4] for r in sp], t == "fracture"); keep = [(r, g) for r, g in zip(sp, got) if g is not None]
    part, src, y = (np.array([r[i] for r, _ in keep]) for i in (0, 1, 3)); y = y.astype(int); Z = np.stack([g[0] for _, g in keep]); F = np.stack([g[1] for _, g in keep])
    # temperature: lowest log loss on validation, every source weighted equally
    v = part == "val"; w = np.zeros(len(y)); 
    for s in set(src[v]): w[v & (src == s)] = 1 / (v & (src == s)).sum()
    nll = lambda T: float(-(w[v] * np.log(np.maximum(soft(Z[v], T)[np.arange(v.sum()), y[v]], 1e-12))).sum() / w[v].sum())
    T = float(min(np.exp(np.linspace(np.log(0.2), np.log(5), 200)), key=nll)); temp[t] = {"temperature": round(T, 4)}
    R["temperature"] = {"T": T, "val_logloss_T1": nll(1.0), "val_logloss_T": nll(T)}; print(t, R["temperature"])
    R["sources"] = {}
    for q in ("test", "unseen"):
        for s in sorted(set(src[part == q])):
            i = (part == q) & (src == s); pred = Z[i].argmax(1); conf = soft(Z[i], max(1.0, T)).max(1) * 100
            R["sources"][s] = {"kind": q, "n": int(i.sum()), "accuracy": float((pred == y[i]).mean()), "sensitivity": {cls[c]: float((pred[y[i] == c] == c).mean()) for c in np.unique(y[i])},
                "ece_T1": ece(Z[i], y[i], 1.0), "ece_T": ece(Z[i], y[i], T), "below_60_percent": float((conf < 60).mean())}
            R["sources"][s]["balanced_accuracy"] = float(np.mean(list(R["sources"][s]["sensitivity"].values()))); print(t, q, s, json.dumps(R["sources"][s]), flush=True)
    # dashboard file, same keys as the old metrics/*.json
    i = part == "test"; pred = Z[i].argmax(1); f1 = f1_score(y[i], pred, labels=range(len(cls)), average=None); hist = res.get("history", {}).get(f"{t}_{size}", [])
    json.dump({"model": t, "architecture": "resnet50", "classes": cls, "accuracy": round(float((pred == y[i]).mean()), 4), "test_accuracy": round(float((pred == y[i]).mean()), 4), "best_val_accuracy": round(max((h["val"] for h in hist), default=0), 4),
        "per_class_f1": {c: round(float(a), 4) for c, a in zip(cls, f1)}, "per_class_f1_by_index": [round(float(a), 4) for a in f1], "macro_f1": round(float(f1.mean()), 4),
        "confusion_matrix": confusion_matrix(y[i], pred, labels=range(len(cls))).tolist(), "temperature": temp[t]["temperature"], "epochs_run": len(hist),
        "history": [{"epoch": h["epoch"], "train_loss": h["loss"], "val_acc": h["val"]} for h in hist], "trained_with": "v5: several hospitals, split by patient or look-alike group, early stopping",
        "test_note": "int8 website model on held-out patients or groups of all training sources; val_acc is the mean balanced accuracy over sources",
        "by_source": {s: {k: (round(a, 4) if isinstance(a, float) else a) for k, a in d.items() if k in ("kind", "n", "accuracy", "balanced_accuracy")} for s, d in R["sources"].items()}}, open(f"{OUT}/{t}.json", "w"), indent=2)
    # scan-type check: recipe of tools/scan_check/train.py, plus v5 validation images of every hospital as examples of the correct scan type
    g = run(t, [r[0] for r in rows], False); k = [i for i, x in enumerate(g) if x is not None]; lg = lambda a: np.log1p(np.maximum(a, 0)); X = lg(np.stack([g[i][1] for i in k])); c = np.array([TYPES.index(rows[i][1]) for i in k]); tr = np.array([rows[i][2] == "train" for i in k])
    o = TYPES.index(OWN[t]); lo = 0.1 if t == "fracture" else 0.3; listed = {os.path.basename(r[0]) for r in rows}; rng = np.random.default_rng(0); extra = {}
    for s in sorted(set(src[v])):
        q = np.array([a for a in np.nonzero(v & (src == s))[0] if os.path.basename(keep[a][0][4]) not in listed]); extra[s] = lg(F[rng.permutation(q)[:150]])
    def fit(skip=None):
        A = np.concatenate([X[tr]] + [e for s, e in extra.items() if s != skip]); a = np.concatenate([c[tr], np.full(len(A) - tr.sum(), o)]); mu, sd = A.mean(0), A.std(0) + 1e-6; A = (A - mu) / sd
        model = lambda C, i: LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A[i], a[i]); fold = np.random.default_rng(0).integers(0, 5, len(a)); best = None
        for C in (0.001, 0.003, 0.01, 0.03, 0.1):      # C by 5-fold cross-validation on training images; test images only report
            ok = []
            for j in range(5): p = model(C, fold != j).predict_proba(A[fold == j])[:, o] >= 0.5; b = a[fold == j] == o; ok.append(p[b].mean() + (~p[~b]).mean())
            if best is None or np.mean(ok) > best[0] + 1e-9: best = (float(np.mean(ok)), C)
        m = model(best[1], slice(None)); return mu, sd, m, best[1], lambda Y: m.predict_proba((Y - mu) / sd)[:, o]
    share = lambda P: {"n": len(P), "passed": round(float((P >= 0.5).mean()), 4), "warned": round(float(((P < 0.5) & (P >= lo)).mean()), 4), "rejected": round(float((P < lo).mean()), 4)}
    mu, sd, clf, C, own = fit(); held = lambda s: lg(F[(src == s) & (part != "val")])
    R["scan_check"] = {"C": C, "added": {s: len(e) for s, e in extra.items()}, "test": {n: share(own(X[~tr & (c == j)])) for j, n in enumerate(TYPES)}, "correct_scans_from_v5_test": {s: share(own(held(s))) for s in sorted(set(src)) if (part[src == s] != "val").any()},
        "same_but_hospital_left_out": {s: share(fit(s)[4](held(s))) for s in extra if len(held(s))}}
    print(t, "scan check", json.dumps(R["scan_check"], indent=1), flush=True)
    npz.update({f"{t}__mu": mu.astype(np.float32), f"{t}__sd": sd.astype(np.float32), f"{t}__W": clf.coef_.astype(np.float32), f"{t}__b": clf.intercept_.astype(np.float32)})
    shutil.copy(f"{V5}/{t}_model_int8.onnx", f"{OUT}/{t}_model_int8.onnx"); shutil.copy(f"{V5}/{t}_fc{'_384' if size == 384 else ''}.npy", f"{OUT}/{t}_fc.npy")
np.savez(f"{OUT}/scan_check_new.npz", classes=np.array(TYPES), **npz)
json.dump(temp, open(f"{OUT}/temperature_new.json", "w"), indent=2); json.dump(rep, open(f"{OUT}/site_report.json", "w"), indent=1)
with zipfile.ZipFile(f"{WORK}/medai_site_files.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)): z.write(f"{OUT}/{f}", f)
print("zip MB", round(os.path.getsize(f"{WORK}/medai_site_files.zip") / 1e6, 1)); print("DONE")
