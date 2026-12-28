"""Concrete crack classification with small CNNs (PyTorch).

    python crack_cnn.py prepare                 decode images, find duplicates, write results/splits.csv
    python crack_cnn.py check                   self-check: parameter counts, output shapes, leak-free split
    python crack_cnn.py train M1:relu:42 ...    train runs, one results/runs/<name>.json each (skips finished runs)
    python crack_cnn.py bench                   training time per epoch of M1-M6 (run with the GPU otherwise idle)
    python crack_cnn.py collapse M4:relu ...    share of 20 seeds that end epoch 1 with a constant output
    python crack_cnn.py recover M4:relu ...     do those runs recover within 10 epochs?
    python crack_cnn.py test M5:relu:42 ...     final evaluation on the held-out set (after model selection only)

Run name = model:activation:seed[:option...]   options: drop (dropout 0.5), aug (flips), surfK (hold out surface K)
"""
import csv, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
DATA = HERE / "Concrete Crack Images for Classification"
OUT = HERE / "results"
RUNS = OUT / "runs"
CACHE = Path.home() / ".cache" / "concrete-cnn"      # 2 GB pixel cache + weights, kept out of OneDrive
DEV = "cuda" if torch.cuda.is_available() else "cpu"

SIZE, SEED, LR, BATCH, EPOCHS, THRESHOLD = 128, 42, 1e-3, 32, 10, 0.5
DUP_COS = 0.90        # high-pass 32x32 thumbnails with cosine above this are the same spot (checked by eye)
N_SURFACES = 5

#        kernel, filters,      pooling
MODELS = {"M1": (3, (16, 32), "max"), "M2": (5, (16, 32), "max"), "M3": (7, (16, 32), "max"),
          "M4": (3, (16,), "max"), "M5": (3, (16, 32, 64), "max"), "M6": (3, (16, 32), "avg")}
ACTS = {"relu": nn.ReLU, "leaky": lambda: nn.LeakyReLU(0.01), "elu": nn.ELU, "gelu": nn.GELU,
        "silu": nn.SiLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


def build(model="M1", act="relu", dropout=0.0):
    """[Conv(same) + act + 2x2 pool] * depth -> Flatten -> Dense 64 + act -> 1 logit (sigmoid is in the loss)."""
    k, filters, pool = MODELS[model]
    layers, c = [], 3
    for f in filters:
        layers += [nn.Conv2d(c, f, k, padding=k // 2), ACTS[act](), (nn.MaxPool2d if pool == "max" else nn.AvgPool2d)(2)]
        c = f
    side = SIZE // 2 ** len(filters)
    layers += [nn.Flatten(), nn.Linear(c * side * side, 64), ACTS[act]()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(64, 1))


def n_params(net):
    return sum(p.numel() for p in net.parameters())


# ---------------------------------------------------------------- data
def _decode(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR))


def duplicate_groups(x):
    """Connected components of near-identical images (exact copies, re-encodings, re-shots of the same spot)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    d = []
    for b in torch.from_numpy(x).split(2000):
        g = F.avg_pool2d(b.to(DEV).permute(0, 3, 1, 2).float().mean(1, keepdim=True), 4)
        h = (g - F.avg_pool2d(F.pad(g, (4,) * 4, mode="reflect"), 9, 1)).flatten(1)   # remove illumination
        d.append(F.normalize(h - h.mean(1, keepdim=True)))
    d, rows, cols = torch.cat(d), [], []
    for i in range(0, len(d), 4000):
        a, b = (d[i:i + 4000] @ d.T > DUP_COS).nonzero(as_tuple=True)
        rows.append((a + i).cpu()); cols.append(b.cpu())
    r, c = torch.cat(rows).numpy(), torch.cat(cols).numpy()
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), (len(x),) * 2), directed=False)[1]


def grouped_split(y, group, seed=SEED, frac=0.15):
    """Class-balanced 70/15/15 split that never separates members of a duplicate group."""
    rng, split = np.random.default_rng(seed), np.full(len(y), "train", dtype="<U5")
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        need = {"test": round(frac * len(idx)), "val": round(frac * len(idx))}
        members = {}
        for i in idx:
            members.setdefault(group[i], []).append(i)
        keys = list(members); rng.shuffle(keys)
        for k in keys:
            for part in need:
                if len(members[k]) <= need[part]:
                    split[members[k]] = part; need[part] -= len(members[k]); break
    return split


def prepare():
    from sklearn.cluster import KMeans
    files = sorted((DATA / "Negative").glob("*.jpg")) + sorted((DATA / "Positive").glob("*.jpg"))
    y = np.array([p.parent.name == "Positive" for p in files], dtype=np.int64)
    # processes, not threads: PIL + numpy on small images is GIL-bound (threads were >30x slower here)
    with ProcessPoolExecutor(16) as ex:
        x = np.stack(list(ex.map(_decode, files, chunksize=100)))
    CACHE.mkdir(parents=True, exist_ok=True); RUNS.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "x128.npy", x)
    group = duplicate_groups(x)
    split = grouped_split(y, group)
    # surface type = k-means on median background colour (median ignores the thin crack); one label per group
    med = np.stack([np.median(a[::4, ::4].reshape(-1, 3), 0) for a in x])
    surf = KMeans(N_SURFACES, n_init=10, random_state=SEED).fit_predict(med)
    first = {}
    surf = np.array([surf[first.setdefault(g, i)] for i, g in enumerate(group)])
    with open(OUT / "splits.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "label", "group", "split", "surface"])
        w.writerows([f"{p.parent.name}/{p.name}", *r] for p, *r in zip(files, y, group, split, surf))
    # how bad would the usual ungrouped random split have been?
    naive = grouped_split(y, np.arange(len(y)))
    tr = set(group[naive == "train"])
    leak = np.mean([g in tr for g in group[naive == "test"]])
    size = np.bincount(group)
    info = dict(images=len(y), groups=len(size), images_with_duplicate=int(size[size > 1].sum()),
                largest_group=int(size.max()), mixed_label_groups=int(sum(len(set(y[group == g])) > 1 for g in np.flatnonzero(size > 1))),
                naive_split_test_leak=float(leak),
                split={s: np.bincount(y[split == s]).tolist() for s in ("train", "val", "test")},
                surfaces={int(s): np.bincount(y[surf == s], minlength=2).tolist() for s in range(N_SURFACES)},
                surface_rgb={int(s): med[surf == s].mean(0).round().tolist() for s in range(N_SURFACES)})
    (OUT / "data_info.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


def table():
    with open(OUT / "splits.csv") as f:
        rows = list(csv.DictReader(f))
    col = lambda k, t=int: np.array([t(r[k]) for r in rows])
    return dict(file=col("file", str), y=col("label"), group=col("group"), split=col("split", str), surface=col("surface"))


def load_x():
    # whole data set fits on the GPU as uint8, so there is no input pipeline to wait for
    return torch.from_numpy(np.load(CACHE / "x128.npy")).to(DEV).permute(0, 3, 1, 2).contiguous()


def split_indices(t, opts=()):
    """Train/val/test indices. surfK: test = all images of surface K, train/val = main split without K."""
    s = [int(o[4:]) for o in opts if o.startswith("surf")]
    if s:
        keep = t["surface"] != s[0]
        parts = (t["split"] != "val") & keep, (t["split"] == "val") & keep, ~keep
    else:
        parts = [t["split"] == p for p in ("train", "val", "test")]
    return [torch.from_numpy(np.flatnonzero(p)).to(DEV) for p in parts]


# ---------------------------------------------------------------- train / evaluate
def to_input(xb):
    """uint8 -> [0, 1]. channels_last is only a memory layout: same maths, ~1.7x faster convolutions here."""
    return (xb.float() / 255).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(net, x, idx):
    net.eval()
    return torch.cat([net(to_input(x[b])).squeeze(1) for b in idx.split(100)])  # 500 overflowed 8 GB with two runs


def metrics(logit, y):
    p = torch.sigmoid(logit) >= THRESHOLD
    y = y.bool()
    tp, fp, fn, tn = [int(v.sum()) for v in (p & y, p & ~y, ~p & y, ~p & ~y)]
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(acc=(tp + tn) / len(y), precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-12),
                loss=F.binary_cross_entropy_with_logits(logit, y.float()).item(), tp=tp, fp=fp, fn=fn, tn=tn)


def parse(name):
    model, act, seed, *opts = name.split(":")
    assert model in MODELS and act in ACTS and all(o in ("drop", "aug") or o.startswith("surf") for o in opts), name
    return model, act, int(seed), opts


def epoch_steps(net, opt, x, y, idx, aug=False):
    net.train()
    for b in idx[torch.randperm(len(idx), device=DEV)].split(BATCH):
        xb = to_input(x[b])
        if aug:                                                     # a flipped crack is still a crack
            r = torch.rand(2, len(b), 1, 1, 1, device=DEV) < 0.5
            xb = torch.where(r[0], xb.flip(3), xb); xb = torch.where(r[1], xb.flip(2), xb)
        loss = F.binary_cross_entropy_with_logits(net(xb).squeeze(1), y[b].float())
        opt.zero_grad(); loss.backward(); opt.step()


def weights(name):
    return CACHE / (name.replace(":", "_") + ".pt")


def run_file(name):
    return RUNS / (name.replace(":", "_") + ".json")


def train(name, x, t):
    model, act, seed, opts = parse(name)
    torch.manual_seed(seed)
    net = build(model, act, 0.5 if "drop" in opts else 0.0).to(DEV, memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=LR, fused=DEV == "cuda")
    y = torch.from_numpy(t["y"]).to(DEV)
    tr, va, te = split_indices(t, opts)
    hist, best, secs = [], None, 0.0
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        epoch_steps(net, opt, x, y, tr, "aug" in opts)
        torch.cuda.synchronize() if DEV == "cuda" else None
        secs += time.time() - t0
        # train metrics are recomputed in eval mode after the epoch, so train/val are directly comparable
        h = dict(epoch=ep, train=metrics(predict(net, x, tr), y[tr]), val=metrics(predict(net, x, va), y[va]))
        hist.append(h)
        if best is None or h["val"]["loss"] < best["val"]["loss"]:
            best = h; torch.save(net.state_dict(), weights(name))
    res = dict(name=name, params=n_params(net), train_seconds=secs, history=hist, best=best)
    if any(o.startswith("surf") for o in opts):                     # stress test: evaluated on the unseen surface
        net.load_state_dict(torch.load(weights(name)))
        res["heldout"] = metrics(predict(net, x, te), y[te])
    run_file(name).write_text(json.dumps(res))
    b, l = best, hist[-1]
    print(f"{name:22s} best ep {b['epoch']:2d}  val acc {b['val']['acc']:.4f} f1 {b['val']['f1']:.4f} loss {b['val']['loss']:.4f}"
          f" | ep10 train/val loss {l['train']['loss']:.4f}/{l['val']['loss']:.4f} | {secs:.0f}s"
          + (f" | held-out {res['heldout']['acc']:.4f}" if "heldout" in res else ""), flush=True)


def test(names, x, t):
    te = split_indices(t)[2]
    y = torch.from_numpy(t["y"]).to(DEV)[te]
    out = {}
    for name in names:
        model, act, _, opts = parse(name)
        net = build(model, act, 0.5 if "drop" in opts else 0.0).to(DEV, memory_format=torch.channels_last)
        net.load_state_dict(torch.load(weights(name)))
        logit = predict(net, x, te)
        out[name] = metrics(logit, y) | dict(prob=torch.sigmoid(logit).tolist())
        print(name, {k: v for k, v in out[name].items() if k != "prob"})
    (OUT / "test.json").write_text(json.dumps(out))


def bench(x, t, steps=300):
    y = torch.from_numpy(t["y"]).to(DEV); tr = split_indices(t)[0]; out = {}
    for m in MODELS:
        net = build(m).to(DEV, memory_format=torch.channels_last); opt = torch.optim.Adam(net.parameters(), lr=LR, fused=DEV == "cuda")
        epoch_steps(net, opt, x, y, tr[:BATCH * 50]); torch.cuda.synchronize(); t0 = time.time()
        epoch_steps(net, opt, x, y, tr[:BATCH * steps]); torch.cuda.synchronize()
        out[m] = (time.time() - t0) / steps * len(tr) / BATCH
        print(m, f"{out[m]:.2f} s/epoch", flush=True)
    (OUT / "bench.json").write_text(json.dumps(out))


def collapse(names, x, t, seeds=range(100, 120)):
    """Dying-unit test. Constant output after epoch 1; recover() checks whether it is permanent."""
    y = torch.from_numpy(t["y"]).to(DEV); tr, va, _ = split_indices(t); f = OUT / "collapse.json"
    for n in names:
        out = json.loads(f.read_text()) if f.exists() else {}
        if n in out: continue
        accs = []
        for s in seeds:
            torch.manual_seed(s)
            net = build(*n.split(":")).to(DEV, memory_format=torch.channels_last)
            epoch_steps(net, torch.optim.Adam(net.parameters(), lr=LR, fused=DEV == "cuda"), x, y, tr)
            logit = predict(net, x, va)
            accs.append(None if logit.std() < 1e-3 else metrics(logit, y[va])["acc"])       # None = constant output
        out[n] = accs; f.write_text(json.dumps(out))
        ok = [a for a in accs if a is not None]
        print(f"{n:12s} collapsed {len(accs) - len(ok)}/{len(accs)}   val acc of the others after 1 epoch: mean {np.mean(ok):.4f} min {min(ok):.4f}", flush=True)


def recover(names, x, t, first_seed=100):
    """Continue the collapsed runs of collapse() to the full 10 epochs: [seed, epoch of recovery or None]."""
    y = torch.from_numpy(t["y"]).to(DEV); tr, va, _ = split_indices(t); f = OUT / "recover.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for n in names:
        out[n] = []
        for s in [first_seed + i for i, a in enumerate(json.loads((OUT / "collapse.json").read_text())[n]) if a is None]:
            torch.manual_seed(s)
            net = build(*n.split(":")).to(DEV, memory_format=torch.channels_last)
            opt, back = torch.optim.Adam(net.parameters(), lr=LR, fused=DEV == "cuda"), None
            for ep in range(1, EPOCHS + 1):
                epoch_steps(net, opt, x, y, tr)
                acc = metrics(predict(net, x, va), y[va])["acc"]
                if acc > 0.9: back = ep; break
            out[n].append([s, back]); print(n, s, "recovered at epoch" if back else "still at", back or round(acc, 4), flush=True)
        f.write_text(json.dumps(out))


def check():
    assert n_params(build("M1")) == 2_102_369                       # number given in the computation plan
    for m, act in [(m, "relu") for m in MODELS] + [("M1", a) for a in ACTS]:
        assert build(m, act)(torch.zeros(2, 3, SIZE, SIZE)).shape == (2, 1)
    m = metrics(torch.tensor([2., 2., -2., -2., 2.]), torch.tensor([1, 0, 1, 0, 1]))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1) and abs(m["f1"] - 2 / 3) < 1e-9
    t = table()
    for p, n in (("train", 14000), ("val", 3000), ("test", 3000)):
        assert np.bincount(t["y"][t["split"] == p]).tolist() == [n, n]
    g = [set(t["group"][t["split"] == p]) for p in ("train", "val", "test")]
    assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2])
    h = {p: {hashlib.md5((DATA / f).read_bytes()).digest() for f in t["file"][t["split"] == p][::1]} for p in ("train", "test")}
    assert not h["train"] & h["test"]                               # independent check on the raw files
    print("ok", {m: n_params(build(m)) for m in MODELS})


if __name__ == "__main__":
    cmd, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "prepare": prepare()
    elif cmd == "check": check()
    elif cmd in ("train", "test", "bench", "collapse", "recover"):
        for n in names: parse(n + ":0" if cmd in ("collapse", "recover") else n)
        x, t = load_x(), table()
        if cmd == "bench": bench(x, t)
        elif cmd == "test": test(names, x, t)
        elif cmd == "collapse": collapse(names, x, t)
        elif cmd == "recover": recover(names, x, t)
        else:
            for n in names:
                if not run_file(n).exists(): train(n, x, t)
    else: print(__doc__)
