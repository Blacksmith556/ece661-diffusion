"""Report tables and figures from docs/results/*.json (no number is typed by hand).
    python paper/make_tables.py
Writes paper/tables/tab_{main,ablation,vweight,drift,x0err,sweep,hparams,spend}.tex, paper/figs/*.pdf (paper-scale
summary plots via scripts/plot_results.py and the DDIM-10 grids via poster/make_assets.py) and paper/numbers.json,
the set of numbers that paper/check_numbers.py allows in the prose.
"""
import csv, glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "docs", "results")
OUT = os.path.join(ROOT, "paper")
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "poster")); sys.path.insert(0, ROOT)

STUDY = ["eps_linear", "eps_cosine", "x0_linear", "x0_cosine", "v_linear", "v_cosine"]
ALL = STUDY + ["eps_cosine_vweight", "cfg_eps_cosine"]
BUDGETS = ["10", "20", "50", "100"]
TEX = {"eps_linear": r"$\varepsilon$, linear", "eps_cosine": r"$\varepsilon$, cosine", "x0_linear": "$x_0$, linear",
       "x0_cosine": "$x_0$, cosine", "v_linear": "$v$, linear", "v_cosine": "$v$, cosine",
       "eps_cosine_vweight": r"$\varepsilon$, cosine, $v$-weighted loss", "cfg_eps_cosine": r"$\varepsilon$, cosine, CFG ($w=0$)"}


def load(kind, name):
    return json.load(open(os.path.join(RES, f"{kind}_{name}.json")))


def name_tex(n):
    return r"\texttt{%s}" % n.replace("_", r"\_")


def _bold_min(vals, fmt):
    m = min(vals)
    return [(r"\textbf{" + fmt % v + "}") if v == m else fmt % v for v in vals]


def _bold_max(vals, fmt):
    m = max(vals)
    return [(r"\textbf{" + fmt % v + "}") if v == m else fmt % v for v in vals]


def _table(colspec, header, rows, mids=()):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule"] + header + [r"\midrule"]
    for i, r in enumerate(rows):
        if i in mids:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main_table():
    """Table 1: the six study models, FID-10k and IS at DDIM 10/20/50/100, best per column in bold."""
    fid = [load("fid", n) for n in STUDY]
    for d in fid:
        assert d["n"] == 10000 and d["ckpt_step"] == 100000, d["name"]
    cols_fid = [[d["ddim"][k]["fid"] for d in fid] for k in BUDGETS]
    cols_is = [[d["ddim"][k]["is_mean"] for d in fid] for k in BUDGETS]
    bf = [_bold_min(c, "%.2f") for c in cols_fid]
    bi = [_bold_max(c, "%.2f") for c in cols_is]
    rows = [[name_tex(d["name"])] + [bf[j][i] for j in range(4)] + [bi[j][i] for j in range(4)] for i, d in enumerate(fid)]
    header = [r"model & \multicolumn{4}{c}{FID-10k $\downarrow$ at DDIM steps} & \multicolumn{4}{c}{IS $\uparrow$ at DDIM steps} \\",
              r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r" & 10 & 20 & 50 & 100 & 10 & 20 & 50 & 100 \\"]
    return _table("@{}l rrrr rrrr@{}", header, rows, mids=(2, 4))


def ablation_table():
    """Table 2: start-timestep ablation (sampling only), eps_cosine and v_cosine, DDIM-10 and 20."""
    rows = []
    for n in ("eps_cosine", "v_cosine"):
        base = load("fid", n); tr = load("ablation", n + "_trailing"); t980 = load("ablation", n + "_t980")
        assert tr["spacing"] == "trailing" and t980["t_start"] == 980 and tr["n"] == t980["n"] == 10000
        for label, d in (("from $t=999$ (study)", base), ("trailing", tr), ("from $t=980$", t980)):
            rows.append([name_tex(n) if label.startswith("from $t=999") else "", label]
                        + ["%.2f / %.2f" % (d["ddim"][k]["fid"], d["ddim"][k]["is_mean"]) for k in ("10", "20")])
    header = [r"model & timestep grid & DDIM-10 & DDIM-20 \\"]
    return _table("@{}l l rr@{}", header, rows, mids=(3,))


def vweight_table():
    """Table 3: eps_cosine vs eps_cosine_vweight vs v_cosine, all budgets plus the mechanism numbers."""
    rows = []
    loss = final_losses()
    for n in ("eps_cosine", "eps_cosine_vweight", "v_cosine"):
        f, dr, x0 = load("fid", n), load("drift", n), load("x0err", n)
        raw999 = [r for r in x0["curve"] if r["t"] == 999][0]["mse"]
        vloss = ("%.1f" % loss[n] if loss[n] > 1 else "%.3f" % loss[n]) if n != "eps_cosine" else "--"
        rows.append([name_tex(n)] + ["%.2f" % f["ddim"][k]["fid"] for k in BUDGETS]
                    + ["%.2f" % f["ddim"]["100"]["is_mean"], "%.3f" % dr["ddim"]["10"]["lpips"], "%.3g" % raw999, vloss])
    header = [r"model & \multicolumn{4}{c}{FID-10k $\downarrow$ at DDIM steps} & IS & LPIPS drift & raw $x_0$ MSE & $v$ loss \\",
              r"\cmidrule(lr){2-5}", r" & 10 & 20 & 50 & 100 & @100 & @DDIM-10 & at $t=999$ & (last 50) \\"]
    return _table("@{}l rrrr r r r r@{}", header, rows)


def drift_table():
    rows = []
    for n in ALL:
        d = load("drift", n)
        rows.append([name_tex(n)] + ["%.4f" % d["ddim"][k]["mse"] for k in BUDGETS] + ["%.3f" % d["ddim"][k]["lpips"] for k in BUDGETS])
    header = [r"model & \multicolumn{4}{c}{MSE vs DDIM-1000} & \multicolumn{4}{c}{LPIPS vs DDIM-1000} \\",
              r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r" & 10 & 20 & 50 & 100 & 10 & 20 & 50 & 100 \\"]
    return _table("@{}l rrrr rrrr@{}", header, rows, mids=(6,))


X0_TS = (10, 100, 300, 500, 700, 900, 980, 999)


def x0err_table():
    rows = []
    for n in ALL:
        c = {r["t"]: r for r in load("x0err", n)["curve"]}
        cells = []
        for t in X0_TS:
            r = c[t]
            s = "%.4f" % r["mse_clipped"]
            if abs(r["mse"] - r["mse_clipped"]) > 0.01 * r["mse_clipped"]:
                s += " (%.3g)" % r["mse"]
            cells.append(s)
        rows.append([name_tex(n)] + cells)
    header = [r"model & " + " & ".join(f"$t={t}$" for t in X0_TS) + r" \\"]
    return _table("@{}l " + "r" * len(X0_TS) + "@{}", header, rows, mids=(6,))


def sweep_table():
    d = json.load(open(os.path.join(RES, "cfg_sweep.json")))
    rows = [["%g" % r["scale"], "%.2f" % r["fid"], "%.2f" % r["is_mean"], "%.3f" % r["accuracy"]] for r in d["scales"]]
    header = [r"$w$ & FID-10k & IS & ResNet-20 accuracy \\"]
    return _table("@{}l rrr@{}", header, rows)


def hparams_table():
    import yaml
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "_base.yaml")))
    m = base["model"]
    rows = [["image size", f"{base['image_size']}x{base['image_size']}, 3 channels, scaled to $[-1,1]$"],
            ["U-Net", f"base {m['base_ch']} channels, multipliers {m['ch_mult']}, {m['num_res_blocks']} residual blocks per level, attention at {m['attn_resolutions']}x{m['attn_resolutions']}, dropout {m['dropout']}, 14.5M parameters"],
            ["$T$", str(base["T"])], ["batch size", str(base["batch_size"])], ["optimizer", f"Adam, lr {base['lr']:g}, {base['warmup']} warm-up steps, gradient clip {base['grad_clip']}"],
            ["steps", str(base["steps"])], ["EMA decay", str(base["ema_decay"])], ["seed", str(base["seed"])],
            ["precision / device", "fp32, one TPU v6e-1 (PyTorch/XLA)"]]
    header = [r"setting & value \\"]
    return _table("@{}l p{0.72\\linewidth}@{}", header, [[a, b.replace("[", "(").replace("]", ")") if a == "U-Net" else b] for a, b in rows])


def spend():
    """Charged dollars per run from docs/spend.log (largest entry per model; polling lines carry 0.00)."""
    out = {}
    lines = list(open(os.path.join(ROOT, "docs", "spend.log"), encoding="utf-8", errors="replace"))
    # the 2k-step pilot (before spend.log existed) is the "pilot" row of the README spend table
    m = re.search(r"^\|\s*pilot\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", open(os.path.join(ROOT, "README.md"), encoding="utf-8", errors="replace").read(), re.M)
    if m:
        lines.append(f"- pilot - - - - ended - {m.group(1)} -")
    for line in lines:
        tok = line.split()
        if len(tok) >= 3 and tok[1] in ALL + ["pilot"]:
            try:
                out[tok[1]] = max(out.get(tok[1], 0.0), float(tok[-2]))
            except ValueError:
                pass
    return out


def spend_table():
    s = spend()
    rows = [[name_tex(n), "%.2f" % s[n]] for n in ALL if n in s]
    if "pilot" in s:
        rows.insert(0, ["pilot (resumed into eps\\_cosine)", "%.2f" % s["pilot"]])
    rows.append([r"\textbf{total}", r"\textbf{%.2f}" % sum(s.values())])
    header = [r"run & charged (USD) \\"]
    return _table("@{}l r@{}", header, rows, mids=(len(rows) - 1,))


def final_losses():
    out = {}
    for n in ALL:
        p = os.path.join(ROOT, "docs", "figs", n, "loss.csv")
        if os.path.exists(p):
            rows = list(csv.DictReader(open(p)))
            out[n] = sum(float(r["loss"]) for r in rows[-50:]) / len(rows[-50:])
    return out


def known_numbers():
    """Every number a sentence may quote: all result values, schedule constants, final losses, spend, derived ratios."""
    vals = []
    for f in glob.glob(os.path.join(RES, "*.json")):
        def walk(o):
            if isinstance(o, dict):
                for v in o.values(): walk(v)
            elif isinstance(o, list):
                for v in o: walk(v)
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                vals.append(float(o))
        walk(json.load(open(f)))
    import torch
    from diffusion.schedules import make_schedule
    derived = {}
    for s in ("linear", "cosine"):
        ab = make_schedule(s).alphas_cumprod.double()
        for t in (980, 999):
            derived[f"{s}_abar_{t}"] = float(ab[t]); derived[f"{s}_alpha_{t}"] = float(ab[t].sqrt())
            derived[f"{s}_inv_alpha_{t}"] = float(1 / ab[t].sqrt()); derived[f"{s}_inv_abar_{t}"] = float(1 / ab[t])
    # drift ratio linear vs cosine at DDIM-10 (MSE), per target
    for tg in ("eps", "x0", "v"):
        derived[f"drift_ratio_{tg}"] = load("drift", f"{tg}_cosine")["ddim"]["10"]["mse"] / load("drift", f"{tg}_linear")["ddim"]["10"]["mse"]
    c = {n: {r["t"]: r for r in load("x0err", n)["curve"]} for n in ("eps_cosine", "x0_cosine", "v_cosine")}
    derived["x0err_999_clipped_ratio_eps_vs_v"] = c["eps_cosine"][999]["mse_clipped"] / c["v_cosine"][999]["mse_clipped"]
    for n, v in final_losses().items():
        derived[f"final_loss_{n}"] = v
    sp = spend()
    for n, v in sp.items():
        derived[f"spend_{n}"] = v
    derived["spend_total"] = sum(sp.values())
    derived["unet_params_M"] = 14.543619
    return {"results": sorted(set(vals)), "derived": derived}


def figures():
    import plot_results, make_assets
    plot_results.set_paper_style(width=5.5, scale=0.72, height=0.52)  # NeurIPS text width 5.5 in
    plot_results.X0ERR_LEGEND = False
    plot_results.main(os.path.join(OUT, "figs"))  # two-panel versions (supplement)
    paper_figures(plot_results)
    make_assets.grids()  # poster/figs/grid_*.png, reused in the sample-strip figure


def paper_figures(pr):
    """Main-text figures: single-panel FID vs steps, raw x0 error only, and a two-panel CFG sweep (FID + accuracy)."""
    import matplotlib.pyplot as plt
    pr.set_font_scale(0.8)
    figs = os.path.join(OUT, "figs")
    # Fig: FID-10k vs DDIM steps, one panel, legend inside
    pr.set_font_scale(0.95)  # drawn at 2.45 in, shown at ~2.1 in next to Table 1; styles are spelled out in the caption
    fig, ax = plt.subplots(figsize=(2.45, 2.3))
    for d in pr.load("fid"):
        ks = sorted(int(k) for k in d["ddim"]); pr.line(ax, d, ks, [d["ddim"][str(k)]["fid"] for k in ks])
    pr.style(ax, "DDIM steps", "FID-10k (lower is better)", "")
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"])
    fig.tight_layout(); pr.save_both(fig, os.path.join(figs, "fid_only")); plt.close(fig)
    pr.set_font_scale(0.8)
    # Fig: raw x0 error per timestep, one panel, legend inside (upper left is empty on the log axis)
    fig, ax = plt.subplots(figsize=(4.6, 2.35))
    for d in pr.load("x0err"):
        ts = [r["t"] for r in d["curve"]]
        ax.plot(ts, [r["mse"] for r in d["curve"]], pr.ls(d), color=pr.COLOR[d["target"]], linewidth=1.8, label=d["name"])
    pr.style(ax, "timestep t", "raw x0 MSE on test images (log)", ""); ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, columnspacing=0.8, handlelength=2.0)
    fig.tight_layout(); pr.save_both(fig, os.path.join(figs, "x0err_raw")); plt.close(fig)
    # Fig: CFG sweep, FID and accuracy panels only; the FID minimum label sits above the curve with an arrow
    d = json.load(open(os.path.join(RES, "cfg_sweep.json"))); ws = [r["scale"] for r in d["scales"]]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.45))
    for ax, key, ylab in ((axes[0], "fid", "FID-10k (lower is better)"), (axes[1], "accuracy", "ResNet-20 accuracy")):
        ax.plot(ws, [r[key] for r in d["scales"]], "-", color=pr.COLOR["eps"], linewidth=1.8, marker="o", markersize=5,
                markerfacecolor="white", markeredgewidth=1.5)
        pr.style(ax, "guidance scale w", ylab, ""); ax.set_xticks([w for w in ws if w == int(w)])
    best = min(d["scales"], key=lambda r: r["fid"])
    axes[0].annotate(f"min {best['fid']:.2f} at w = {best['scale']:g}", (best["scale"], best["fid"]), xytext=(1.4, 22.0),
                     fontsize=8, color=pr.INK, arrowprops=dict(arrowstyle="-", color=pr.AXIS, linewidth=0.8))
    axes[1].axhline(d["classifier_test_acc"], color=pr.AXIS, linewidth=1, linestyle="--")
    axes[1].annotate(f"real test images: {d['classifier_test_acc']:.3f}", (ws[-1], d["classifier_test_acc"]), xytext=(-4, -12),
                     textcoords="offset points", ha="right", fontsize=8, color=pr.INK)
    axes[0].set_xlabel("guidance scale w\nout = uncond + (1 + w) (cond - uncond)", color=pr.INK)
    fig.tight_layout(); pr.save_both(fig, os.path.join(figs, "cfg_two")); plt.close(fig)
    # Supplement: clipped x0 error (one panel) and trajectory drift (two panels) at normal height, legends inside
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for d in pr.load("x0err"):
        ts = [r["t"] for r in d["curve"]]
        ax.plot(ts, [r["mse_clipped"] for r in d["curve"]], pr.ls(d), color=pr.COLOR[d["target"]], linewidth=1.8, label=d["name"])
    pr.style(ax, "timestep t", "clipped x0 MSE on test images (log)", ""); ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2, columnspacing=0.8, handlelength=2.0)
    fig.tight_layout(); pr.save_both(fig, os.path.join(figs, "x0err_clipped")); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.2))
    for d in pr.load("drift"):
        ks = sorted(int(k) for k in d["ddim"])
        pr.line(axes[0], d, ks, [d["ddim"][str(k)]["mse"] for k in ks]); pr.line(axes[1], d, ks, [d["ddim"][str(k)]["lpips"] for k in ks])
    pr.style(axes[0], "DDIM steps k", "MSE vs DDIM-1000 (pixels in [-1, 1])", ""); pr.style(axes[1], "DDIM steps k", "LPIPS vs DDIM-1000", "")
    for ax in axes:
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); pr.save_both(fig, os.path.join(figs, "drift_supp")); plt.close(fig)


def main():
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True); os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    for name, fn in (("main", main_table), ("ablation", ablation_table), ("vweight", vweight_table), ("drift", drift_table),
                     ("x0err", x0err_table), ("sweep", sweep_table), ("hparams", hparams_table), ("spend", spend_table)):
        open(os.path.join(OUT, "tables", f"tab_{name}.tex"), "w", encoding="utf-8").write(fn())
    json.dump(known_numbers(), open(os.path.join(OUT, "numbers.json"), "w"), indent=1)
    figures()
    print("wrote", os.path.join(OUT, "tables"), os.path.join(OUT, "figs"), os.path.join(OUT, "numbers.json"))


if __name__ == "__main__":
    main()
