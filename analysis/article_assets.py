"""Genera las figuras del artículo y los datos para Typst a partir de results/."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

R = Path(__file__).resolve().parent.parent / "results"
OUT = R / "articulo"
OUT.mkdir(exist_ok=True)
df = pd.concat([pd.read_csv(R / "browser_results.csv"), pd.read_csv(R / "python_results.csv")])
df = df[df["error"].isna()]
P = df.pivot_table(index=["d", "n"], columns="impl", values="ms_per_epoch")
T = df.pivot_table(index=["d", "n"], columns="impl", values="transfer_ms")
P["best_cpu"] = P[["numpy-cpu", "tf-cpu"]].min(axis=1)
P["S_cpu"] = P["best_cpu"] / P["webgpu"]
P["S_tfjs_webgpu"] = P["tfjs-webgpu"] / P["webgpu"]
P["S_tfjs_webgl"] = P["tfjs-webgl"] / P["webgpu"]
gain = P["best_cpu"] - P["webgpu"]
P["E_star"] = np.where(gain > 0, T["webgpu"] / gain, np.inf)
P.to_csv(OUT / "resumen.csv")

NAMES = {"webgpu": "WebGPU (propio)", "tfjs-webgpu": "TF.js WebGPU", "tfjs-webgl": "TF.js WebGL",
         "numpy-cpu": "NumPy CPU", "tf-cpu": "TensorFlow CPU"}
STY = {"webgpu": ("#d55e00", "o", "-"), "tfjs-webgpu": ("#0072b2", "s", "--"), "tfjs-webgl": ("#56b4e9", "^", ":"),
       "numpy-cpu": ("#009e73", "D", "-"), "tf-cpu": ("#7f7f7f", "v", "--")}
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": .3, "font.family": "serif"})

L = {
 "es": dict(ms="ms por época", prop="WebGPU (propio)", cpu="Frente a la mejor CPU (NumPy o TensorFlow)", tfw="Frente a TF.js WebGPU",
            buf="Buffers de almacenamiento\nXt, y, θ, r, parciales", uni="Uniform\nn, d+1, bloques, α/m", cpubox="CPU (JS)\nXt, y, θ = 0",
            k1="1. residual\nr = Xθ − y\n1 hilo por muestra", k2="2. gradient\nbloque (c, j): Σ Xt[j,i]·r[i]\nárbol en memoria compartida",
            k3="3. update\nθ ← θ − (α/m)·Σ parciales\n1 hilo por parámetro", rep="los tres kernels se repiten en cada época dentro de un mismo compute pass"),
 "en": dict(ms="ms per epoch", prop="WebGPU (ours)", cpu="Against the best CPU (NumPy or TensorFlow)", tfw="Against TF.js WebGPU",
            buf="Storage buffers\nXt, y, θ, r, partials", uni="Uniform\nn, d+1, chunks, α/m", cpubox="CPU (JS)\nXt, y, θ = 0",
            k1="1. residual\nr = Xθ − y\n1 thread per sample", k2="2. gradient\nblock (c, j): Σ Xt[j,i]·r[i]\nshared-memory tree",
            k3="3. update\nθ ← θ − (α/m)·Σ partials\n1 thread per parameter", rep="the three kernels repeat every epoch inside one compute pass"),
}
for lg, t in L.items():
    NM = dict(NAMES); NM["webgpu"] = t["prop"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, d in zip(axs, [2, 10, 50, 100]):
        for k, (c, mk, ls) in STY.items():
            sr = P.loc[d][k]
            ax.plot(sr.index, sr.values, color=c, marker=mk, ls=ls, ms=3, lw=1, label=NM[k])
        ax.set(xscale="log", yscale="log", title=f"D = {d}", xlabel="N")
    axs[0].set_ylabel(t["ms"]); axs[0].legend(fontsize=5.5, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / f"fig_tiempos_{lg}.pdf"); fig.savefig(OUT / f"fig_tiempos_{lg}.png", dpi=300); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    cols = {2: "#d55e00", 10: "#e69f00", 50: "#0072b2", 100: "#009e73"}
    for d in [2, 10, 50, 100]:
        sr = P.loc[d]
        axs[0].plot(sr.index, sr["S_cpu"], marker="o", ms=3, lw=1, color=cols[d], label=f"D = {d}")
        axs[1].plot(sr.index, sr["S_tfjs_webgpu"], marker="o", ms=3, lw=1, color=cols[d], label=f"D = {d}")
    for ax, tt in zip(axs, [t["cpu"], t["tfw"]]):
        ax.axhline(1, color="k", lw=.8); ax.set(xscale="log", yscale="log", xlabel="N", ylabel="S = T_ref / T_WebGPU"); ax.set_title(tt, fontsize=7.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_yticks([0.1, 0.2, 0.5, 1, 2]); axs[1].set_yticks([1, 2, 4, 6])
    axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / f"fig_speedup_{lg}.pdf"); fig.savefig(OUT / f"fig_speedup_{lg}.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 38)
    def box(x, y, w, h, tx, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="k", lw=.8)); ax.text(x + w / 2, y + h / 2, tx, ha="center", va="center", fontsize=6.2)
    def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=.8))
    box(1, 26, 17, 10, t["cpubox"], "#eeeeee")
    box(24, 26, 30, 10, t["buf"], "#dbe9f6")
    box(62, 26, 26, 10, t["uni"], "#f6ecd4")
    arr(18, 31, 24, 31); arr(62, 31, 54, 31)
    box(1, 4, 28, 13, t["k1"], "#fbe3d3")
    box(35, 4, 33, 13, t["k2"], "#fbe3d3")
    box(74, 4, 25, 13, t["k3"], "#fbe3d3")
    arr(29, 10.5, 35, 10.5); arr(68, 10.5, 74, 10.5)
    arr(30, 26, 15, 17); arr(39, 26, 48, 17); arr(50, 26, 86, 17)
    ax.text(50, 0.4, t["rep"], ha="center", fontsize=6, style="italic")
    fig.savefig(OUT / f"fig_arquitectura_{lg}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"fig_arquitectura_{lg}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Datos para Typst
def f(x, nd=3):
    return "∞" if not np.isfinite(x) else (f"{x:.{nd}f}" if x < 100 else f"{x:.0f}")
lines = ["#let ms_rows = ("]
for d in [2, 10, 50, 100]:
    s = P.loc[d, 1000000]
    lines.append(f'  ("{d}", "{f(s["webgpu"],2)}", "{f(s["tfjs-webgpu"],2)}", "{f(s["tfjs-webgl"],1)}", "{f(s["numpy-cpu"],2)}", "{f(s["tf-cpu"],2)}"),')
lines.append(")\n#let sp_rows = (")
for d in [2, 10, 50, 100]:
    for n in [1000, 10000, 100000, 1000000]:
        s = P.loc[(d, n)]
        lines.append(f'  ("{d}", "{n}", "{f(s["S_cpu"],2)}", "{f(s["S_tfjs_webgpu"],2)}", "{f(s["S_tfjs_webgl"],1)}", "{f(s["E_star"],0)}"),')
lines.append(")")
(OUT / "datos.typ").write_text("\n".join(lines), encoding="utf-8")
print(P.round(3).to_string())
tt = df[df.impl == "webgpu"].set_index(["d", "n"])[["init_ms", "transfer_ms"]]
print(tt.round(1).to_string())
print(df.groupby("impl")["init_ms"].agg(["min", "max"]))
