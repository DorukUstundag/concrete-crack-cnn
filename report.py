"""Tables, figures and network drawings for note.tex, all generated from results/ (nothing is typed in by hand).

    python report.py select      print the validation ranking and the chosen configuration
    python report.py dead        share of dead dense units in the trained ReLU models -> results/dead.json
    python report.py             write report/*.tex and report/*.pdf

Selection rule: lowest mean validation loss over the seeds, one stage at a time
(architecture -> activation -> regularisation). The test set is never read by select().
"""
import json, math, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from torch import nn

import crack_cnn as cc

REP = cc.HERE / "report"
SEEDS = (42, 43, 44)
REG = ("", ":drop", ":aug", ":drop:aug")
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
ACT_NAME = dict(relu="ReLU", leaky="Leaky ReLU", elu="ELU", gelu="GELU", silu="SiLU", tanh="Tanh", sigmoid="Sigmoid")
REG_NAME = {"": "none", ":drop": "dropout 0.5", ":aug": "flips", ":drop:aug": "dropout + flips"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 9, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False, "savefig.bbox": "tight"})


def name(model, act, seed, opts=""):
    return f"{model}:{act}:{seed}{opts}"


def runs(model, act, opts=""):
    """The runs of one configuration, one per seed; empty unless all seeds are finished."""
    f = [cc.run_file(name(model, act, s, opts)) for s in SEEDS]
    return [json.loads(p.read_text()) for p in f] if all(p.exists() for p in f) else []


def stat(rs, key, part="val"):
    v = [r["best"][part][key] for r in rs]
    return np.mean(v), np.std(v, ddof=1)


def ok(rs):
    """Runs that did not collapse to a constant output (loss ln 2). Tables average these and count the others."""
    return [r for r in rs if r["best"]["val"]["loss"] < .69]


def pick(cands):                                                    # collapsed runs count here, with their loss of ln 2
    done = {c: stat(runs(*c), "loss")[0] for c in cands if runs(*c)}
    return min(done, key=done.get)


def select():
    m = pick([(m, "relu") for m in cc.MODELS])[0]
    a = pick([(m, a) for a in cc.ACTS])[1]
    return m, a, pick([(m, a, o) for o in REG])[2]


# ---------------------------------------------------------------- tables
def pct(ms):
    return f"${100 * ms[0]:.2f} \\pm {100 * ms[1]:.2f}$"


def num(ms):
    return f"${ms[0]:.4f} \\pm {ms[1]:.4f}$"


def write_table(fname, cols, head, rows, best=None):
    body = [" & ".join((r"\textbf{%s}" % c if i == best and j == 0 else str(c)) for j, c in enumerate(r)) + r" \\"
            for i, r in enumerate(rows)]
    (REP / fname).write_text("\n".join([r"\begin{tabular}{%s}\toprule" % cols, " & ".join(head) + r" \\ \midrule", *body,
                                        r"\bottomrule\end{tabular}"]), encoding="utf8")


def tables(m, a, o):
    bench = json.loads((cc.OUT / "bench.json").read_text())
    ms = [k for k in cc.MODELS if runs(k, "relu")]
    write_table("tab_models.tex", "lrrcccccc", ["Model", "Parameters", "s/epoch", "Collapsed", "Accuracy (\\%)", "Precision (\\%)", "Recall (\\%)", "F1 (\\%)", "Loss"],
                [[k, f"{cc.n_params(cc.build(k)):,}", f"{bench[k]:.1f}", f"{3 - len(ok(rs))}/3", *(pct(stat(ok(rs), q)) for q in ("acc", "precision", "recall", "f1")),
                  num(stat(ok(rs), "loss"))] for k in ms for rs in [runs(k, "relu")]], ms.index(m))
    acts = [k for k in cc.ACTS if runs(m, k)]
    write_table("tab_acts.tex", "lccccc", ["Activation", "Collapsed", "Val. accuracy (\\%)", "Val. F1 (\\%)", "Val. loss", "Best epochs"],
                [[ACT_NAME[k], f"{3 - len(ok(rs))}/3", *((pct(stat(ok(rs), "acc")), pct(stat(ok(rs), "f1")), num(stat(ok(rs), "loss"))) if len(ok(rs)) > 1 else ["--"] * 3),
                  ", ".join(str(r["best"]["epoch"]) for r in ok(rs))] for k in acts for rs in [runs(m, k)]], acts.index(a))
    regs = [k for k in REG if runs(m, a, k)]
    last = lambda rs, p, q="loss": np.mean([r["history"][-1][p][q] for r in rs])
    write_table("tab_reg.tex", "lccccc", ["Regularisation", "Val. acc.\\ (\\%)", "Val. loss", "Train loss, ep.\\ 10", "Val. loss, ep.\\ 10", "Ratio"],
                [[REG_NAME[k], pct(stat(rs, "acc")), num(stat(rs, "loss")), f"{last(rs, 'train'):.4f}", f"{last(rs, 'val'):.4f}",
                  f"{last(rs, 'val') / last(rs, 'train'):.1f}"] for k in regs for rs in [runs(m, a, k)]], regs.index(o))


def collapse_table():
    if not (cc.OUT / "collapse.json").exists(): return
    rows, dead = [], json.loads((cc.OUT / "dead.json").read_text())
    for k, v in sorted(json.loads((cc.OUT / "collapse.json").read_text()).items(), key=lambda kv: (kv[0].split(":")[1] != "relu", kv[0])):
        m, a = k.split(":"); good = [100 * u for u in v if u is not None]
        rows.append([m, ACT_NAME[a], f"{len(v) - len(good)}/{len(v)}", f"{np.mean(good):.2f}" if good else "--", f"{min(good):.2f}" if good else "--",
                     " / ".join(f"{100 * u:.0f}" for u in dead[m]) if a == "relu" else "--"])
    write_table("tab_collapse.tex", "llcccc", ["Model", "Activation", "Collapsed", "Mean val.\\ acc.\\ (\\%)", "Lowest val.\\ acc.\\ (\\%)", "Dead dense units (\\%)"], rows)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def heldout_tables(m, a, o):
    if (cc.OUT / "test.json").exists():
        t = json.loads((cc.OUT / "test.json").read_text())
        rows = [[f"seed {n.split(':')[2]}" + (" (reported)" if n.split(":")[2] == "42" else ""),
                 *(f"{100 * v[q]:.2f}" for q in ("acc", "precision", "recall", "f1")), f"{v['loss']:.4f}", v["fp"], v["fn"]] for n, v in t.items()]
        write_table("tab_test.tex", "lccccccc", ["Model", "Accuracy (\\%)", "Precision (\\%)", "Recall (\\%)", "F1 (\\%)", "Loss", "FP", "FN"], rows, 0)
        r = t[name(m, a, 42, o)]
        n = r["tp"] + r["tn"] + r["fp"] + r["fn"]
        lo, hi = wilson(r["tp"] + r["tn"], n)
        (REP / "test_ci.tex").write_text(f"${100 * lo:.2f}\\%$ to ${100 * hi:.2f}\\%$%")
    info, rows = json.loads((cc.OUT / "data_info.json").read_text()), []
    for k in sorted(range(cc.N_SURFACES), key=lambda k: sum(info["surface_rgb"][str(k)])):
        f = cc.run_file(name(m, a, 42, f"{o}:surf{k}"))
        if f.exists():
            r = json.loads(f.read_text()); h = r["heldout"]; neg, pos = info["surfaces"][str(k)]
            rgb = [int(v) for v in info["surface_rgb"][str(k)]]
            rows.append([r"\textcolor[RGB]{%d,%d,%d}{\rule{1.2em}{1.2ex}} (%d, %d, %d)" % (*rgb, *rgb), f"{neg:,} / {pos:,}", f"{100 * r['best']['val']['acc']:.2f}",
                         *(f"{100 * h[q]:.2f}" for q in ("acc", "precision", "recall", "f1"))])
    if rows:
        write_table("tab_surf.tex", "lcccccc", ["Surface left out (mean RGB)", "Neg / Pos", "Val. acc.\\ (\\%)", "Accuracy (\\%)", "Precision (\\%)", "Recall (\\%)", "F1 (\\%)"], rows)


# ---------------------------------------------------------------- figures
def save(fig, fname):
    fig.savefig(REP / fname, dpi=200); plt.close(fig)


def curves(configs, titles, fname, loss_top=0.12, acc_bottom=0.96):
    """Train/val accuracy and loss per epoch: thick = mean over seeds, thin = single seeds."""
    fig, ax = plt.subplots(2, len(configs), figsize=(1.55 * len(configs) + .6, 3.5), sharex=True, sharey="row", squeeze=False)
    for j, (c, title) in enumerate(zip(configs, titles)):
        for i, q in enumerate(("acc", "loss")):
            for part, col in (("train", BLUE), ("val", ORANGE)):
                v = np.array([[h[part][q] for h in r["history"]] for r in ok(runs(*c))])
                ax[i, j].plot(range(1, v.shape[1] + 1), v.T, color=col, lw=.6, alpha=.35)
                ax[i, j].plot(range(1, v.shape[1] + 1), v.mean(0), color=col, label=dict(train="training", val="validation")[part])
        ax[0, j].set_title(title); ax[1, j].set_xlabel("epoch"); ax[1, j].set_xticks([1, 5, 10])
    ax[0, 0].set_ylabel("accuracy"); ax[1, 0].set_ylabel("loss (BCE)")
    ax[0, 0].set_ylim(acc_bottom, 1); ax[1, 0].set_ylim(0, loss_top)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.05))
    fig.tight_layout(); save(fig, fname)


def dots(configs, labels, fname):
    """Validation loss and accuracy per configuration: small dots = seeds, large = mean."""
    fig, ax = plt.subplots(1, 2, figsize=(6.3, .27 * len(configs) + .8), sharey=True)
    for i, c in enumerate(configs):
        for x, q, k in ((ax[0], "loss", 1), (ax[1], "acc", 100)):
            v = [k * r["best"]["val"][q] for r in ok(runs(*c))]
            if not v: x.text(.5, i, "all runs collapsed", transform=x.get_yaxis_transform(), ha="center", va="center", color=MUTED); continue
            x.plot(v, [i] * len(v), "o", ms=3.5, color="#9dc8f7"); x.plot(np.mean(v), i, "o", ms=7, color=BLUE, mec="white", mew=1)
    ax[0].set_yticks(range(len(configs)), labels); ax[0].set_ylim(len(configs) - .4, -.6)
    ax[0].set_xlabel("validation loss (lower is better)"); ax[1].set_xlabel("validation accuracy, % (higher is better)")
    fig.tight_layout(); save(fig, fname)


def confusion(r, fname):
    c = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(2.5, 2.3)); ax.imshow(c, cmap=RAMP, vmin=0, vmax=c.sum() / 2); ax.grid(False)
    for (i, j), v in np.ndenumerate(c):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12, color="white" if v > c.sum() / 4 else INK)
    ax.set_xticks([0, 1], ["no crack", "crack"]); ax.set_yticks([0, 1], ["no crack", "crack"], rotation=90, va="center")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.tick_params(length=0); ax.spines[:].set_visible(False); save(fig, fname)


def load(n):
    model, act, _, opts = cc.parse(n)
    net = cc.build(model, act, .5 if "drop" in opts else 0.)
    net.load_state_dict(torch.load(cc.weights(n), map_location="cpu")); return net.eval()


def feature_maps(net, img, fname, k=8):
    """First image row: input; then the k channels with the highest spatial variance after each activation."""
    maps, h = [], cc.to_input(torch.from_numpy(img.copy()).permute(2, 0, 1)[None])
    with torch.no_grad():
        for i, layer in enumerate(net):
            if isinstance(layer, nn.Flatten): break
            h = layer(h)
            if i % 3 == 1: maps.append(h[0])
    fig, ax = plt.subplots(len(maps), k + 1, figsize=(6.6, .78 * len(maps) + .1), squeeze=False)
    for a in ax.flat: a.axis("off")
    ax[0, 0].imshow(img); ax[0, 0].set_title("input", fontsize=7)
    for i, m in enumerate(maps):
        for j, ch in enumerate(m.flatten(1).var(1).argsort(descending=True)[:k]):
            ax[i, j + 1].imshow(m[ch], cmap="gray"); ax[i, j + 1].set_title(f"conv{i + 1}, #{int(ch) + 1}", fontsize=6, pad=2)
    fig.subplots_adjust(wspace=.06, hspace=.22); save(fig, fname)


def examples(x, y, idx, prob, fname, n=8):
    """Row 1: random correct predictions. Rows 2-3: the most confident false negatives and false positives."""
    pred, rng = prob >= cc.THRESHOLD, np.random.default_rng(0)
    ok = [rng.choice(np.flatnonzero((pred == y) & (y == c)), n // 2, replace=False) for c in (1, 0)]
    fn, fp = np.flatnonzero(~pred & (y == 1)), np.flatnonzero(pred & (y == 0))
    rows = [("correct", np.concatenate(ok)), ("missed crack\n(FN)", fn[prob[fn].argsort()][:n]), ("false alarm\n(FP)", fp[(-prob[fp]).argsort()][:n])]
    fig, ax = plt.subplots(3, n, figsize=(6.6, 3.0))
    for a in ax.flat: a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    for r, (lab, sel) in enumerate(rows):
        ax[r, 0].set_ylabel(lab, fontsize=7)
        for c, i in enumerate(sel):
            ax[r, c].imshow(x[idx[i]]); ax[r, c].set_title(f"p = {prob[i]:.2f}", fontsize=6.5, pad=2)
    fig.subplots_adjust(wspace=.06, hspace=.25); save(fig, fname)


def samples(x, t, fname, n=5):
    """Two rows (classes) of random training images, one pair of columns per surface cluster."""
    rng = np.random.default_rng(1); fig, ax = plt.subplots(2, 2 * n, figsize=(6.6, 1.5))
    order = np.argsort([np.median(x[np.flatnonzero(t["surface"] == s)[:200], ::8, ::8]) for s in range(n)])
    for r in (0, 1):
        for c, s in enumerate(np.repeat(order, 2)):
            ax[r, c].imshow(x[rng.choice(np.flatnonzero((t["y"] == r) & (t["surface"] == s) & (t["split"] == "train")))])
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].spines[:].set_visible(False)
        ax[r, 0].set_ylabel(("no crack", "crack")[r], fontsize=7)
    fig.subplots_adjust(wspace=.05, hspace=.05); save(fig, fname)


# ---------------------------------------------------------------- activation health
@torch.no_grad()
def unit_health(n, x, idx):
    """Per layer: share of units that are zero for every validation image (dead) and the mean share of zero outputs."""
    net, out, alive, zeros = load(n).to(cc.DEV), [], None, None
    pos = [i for i, l in enumerate(net) if isinstance(l, type(cc.ACTS[cc.parse(n)[1]]()))]
    alive, zeros = {i: 0 for i in pos}, {i: 0. for i in pos}
    for b in idx.split(200):
        h = cc.to_input(x[b])
        for i, layer in enumerate(net):
            h = layer(h)
            if i in alive:                                          # a conv unit is a channel, a dense unit a neuron
                on = (h != 0).flatten(2) if h.ndim == 4 else (h != 0)[..., None]
                alive[i] = alive[i] + on.any(2).sum(0); zeros[i] += (~on).float().mean().item() * len(b)
    return [((alive[i] == 0).float().mean().item(), zeros[i] / len(idx)) for i in pos]


# ---------------------------------------------------------------- network drawing
def network_tikz(model, act, dropout, fname):
    """Feature-map volumes in the usual 3-D box style; every size and label is read from the PyTorch model."""
    net, K = cc.build(model, act, dropout), .33                      # K = foreshortening of the depth axis
    S = lambda n: .35 + 3.0 * n / cc.SIZE                            # pixels -> cm
    W = lambda c: .10 + .011 * c                                     # channels -> cm
    out, x = [], 0.

    def box(x0, w, h, d, col):
        P = lambda a, b, z: f"({x0 + a * w + K * (z - .5) * d:.3f},{(b - .5) * h + K * (z - .5) * d:.3f})"
        for face, shade in (([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], col), ([(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], col + "!70!white"),
                            ([(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)], col + "!85!black")):
            out.append(rf"\filldraw[fill={shade},draw=black!60,line width=.3pt] {' -- '.join(P(*p) for p in face)} -- cycle;")

    def label(cx, h, d, txt):
        out.append(rf"\node[anchor=north,align=center,font=\scriptsize] at ({cx:.3f},{-S(cc.SIZE) * (1 + K) / 2 - .15:.3f}) {{{txt}}};")

    def arrow(a, b):
        out.append(rf"\draw[-{{Stealth[length=5pt]}},black!65,line width=.7pt] ({a:.3f},0) -- ({b:.3f},0);")

    side, c, n_conv, h = cc.SIZE, 3, 0, S(cc.SIZE)
    box(x, W(3), h, h, "netinput"); label(x, h, h, rf"input\\{side}$\times${side}$\times$3"); end = x + W(3) + K * h / 2
    layers, pend = list(net), None
    for i, l in enumerate(layers):
        if isinstance(l, nn.Conv2d):
            n_conv += 1; c, h = l.out_channels, S(side); x0 = end + .65 + K * h / 2
            arrow(end + .03, x0 - K * h / 2 - .04)
            box(x0, W(c), h, h, "netconv"); box(x0 + W(c), .09, h, h, "netact")
            label(x0 + W(c) / 2 - .1, h, h, rf"conv{n_conv} {l.kernel_size[0]}$\times${l.kernel_size[1]}\\{ACT_NAME[act]}\\{side}$\times${side}$\times${c}")
            end = x0 + W(c) + .09 + K * h / 2
        elif isinstance(l, (nn.MaxPool2d, nn.AvgPool2d)):
            side //= 2; h = S(side); x0 = end + .65 + K * h / 2
            arrow(end + .03, x0 - K * h / 2 - .04); box(x0, W(c), h, h, "netpool")
            label(x0 + W(c) / 2, h, h, rf"{'max' if isinstance(l, nn.MaxPool2d) else 'avg'} pool\\2$\times$2\\{side}$\times${side}$\times${c}"); end = x0 + W(c) + K * h / 2
        elif isinstance(l, nn.Flatten):
            n = layers[i + 1].in_features; x0 = end + .75; arrow(end + .03, x0 - .04); box(x0, .14, 4.0, .14, "netdense")
            label(x0 + .07, 0, 0, rf"flatten\\{n:,}"); end = x0 + .14
        elif isinstance(l, nn.Linear):
            last = l.out_features == 1; x0 = end + 1.45; prev, hh = (1.9, .3) if last else (4.0, 1.9)
            for y0, y1 in ((prev / 2, hh / 2), (-prev / 2, -hh / 2)):       # fan = fully connected
                out.append(rf"\draw[black!35,line width=.4pt] ({end + .03:.3f},{y0:.3f}) -- ({x0:.3f},{y1:.3f});")
            arrow(end + .06, x0 - .04); box(x0, .14 if not last else .3, hh, .14 if not last else .3, "netout" if last else "netdense")
            drop = r"\\dropout 0.5" if dropout and not last else ""
            label(x0 + .1, 0, 0, r"output\\sigmoid\\1" if last else rf"dense\\{ACT_NAME[act]}\\{l.out_features}{drop}")
            end = x0 + (.3 if last else .14)
    out.append(rf"\node[anchor=west,align=left,font=\scriptsize] at ({end + .1:.3f},0) {{$P(\mathrm{{crack}})$}};")
    (REP / fname).write_text("\\begin{tikzpicture}\n" + "\n".join(out) + "\n\\end{tikzpicture}%\n", encoding="utf8")


def main():
    REP.mkdir(exist_ok=True); m, a, o = select(); final = name(m, a, 42, o); print("final configuration:", final)
    t, x = cc.table(), np.load(cc.CACHE / "x128.npy", mmap_mode="r")
    tables(m, a, o); heldout_tables(m, a, o); collapse_table()
    ms = [k for k in cc.MODELS if runs(k, "relu")]
    curves([(k, "relu") for k in ms], ms, "fig_curves.pdf")
    acts = [k for k in cc.ACTS if runs(m, k)]; dots([(m, k) for k in acts], [ACT_NAME[k] for k in acts], "fig_acts.pdf")
    regs = [k for k in REG if runs(m, a, k)]; curves([(m, a, k) for k in regs], [REG_NAME[k] for k in regs], "fig_reg.pdf")
    samples(x, t, "fig_samples.pdf")
    network_tikz("M1", "relu", 0., "net_M1.tex"); network_tikz(m, a, .5 if "drop" in o else 0., "net_final.tex")
    if (cc.OUT / "test.json").exists():
        r = json.loads((cc.OUT / "test.json").read_text())[final]; te = np.flatnonzero(t["split"] == "test"); prob = np.array(r["prob"])
        confusion(r, "fig_confusion.pdf"); examples(x, t["y"][te], te, prob, "fig_examples.pdf")
        feature_maps(load(final), x[te[np.flatnonzero((t["y"][te] == 1) & (prob > .99))[3]]], "fig_features.pdf")
    tex = lambda s: s.replace("_", r"\_")
    (REP / "final.tex").write_text("\n".join([rf"\newcommand\finalmodel{{{m}}}", rf"\newcommand\finalact{{{ACT_NAME[a]}}}",
                                              rf"\newcommand\finalreg{{{REG_NAME[o]}}}", rf"\newcommand\finalrun{{{tex(final)}}}"]), encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        for k in [(m, "relu") for m in cc.MODELS] + [(select()[0], a) for a in cc.ACTS] + [(*select()[:2], o) for o in REG]:
            if runs(*k): print(f"{':'.join(k):16s} val loss {stat(runs(*k), 'loss')[0]:.4f} +- {stat(runs(*k), 'loss')[1]:.4f}   val acc {stat(runs(*k), 'acc')[0]:.4f}")
        print("chosen:", select())
    elif sys.argv[1:] == ["dead"]:
        x, va = cc.load_x(), cc.split_indices(cc.table())[1]
        d = {k: [unit_health(name(k, "relu", s), x, va)[-1][0] for s in SEEDS] for k in cc.MODELS}
        (cc.OUT / "dead.json").write_text(json.dumps(d)); print(d)
    else: main()
