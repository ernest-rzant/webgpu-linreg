"""Une los CSV del navegador y de Python y calcula speedup, punto de equilibrio
y gráficas.  Uso:  python analyze.py  (lee ../results/*.csv)"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / "results"
frames = [pd.read_csv(R / f) for f in ("browser_results.csv", "python_results.csv") if (R / f).exists()]
if not frames:
    sys.exit("No hay CSV en results/")
df = pd.concat(frames, ignore_index=True)
df = df[df["error"].isna() & df["fit_ms"].notna()].copy()
df["total_ms"] = df["transfer_ms"] + df["fit_ms"]  # sin inicialización

W = "webgpu"
refs = [i for i in df["impl"].unique() if i != W]
w = df[df.impl == W].set_index(["n", "d"])

# Tabla principal: ms/época, MSE, R² por configuración
main = df.pivot_table(index=["d", "n"], columns="impl", values="ms_per_epoch")
main.to_csv(R / "tabla_ms_por_epoca.csv")
acc = df.pivot_table(index=["d", "n"], columns="impl", values=["mse", "r2"])
acc.to_csv(R / "tabla_precision.csv")

# Speedup S = T_ref / T_webgpu (solo cómputo, y cómputo + transferencia)
rows = []
for ref in refs:
    r = df[df.impl == ref].set_index(["n", "d"])
    for key in w.index.intersection(r.index):
        n, d = key
        s_fit = r.loc[key, "fit_ms"] / w.loc[key, "fit_ms"]
        s_tot = (r.loc[key, "total_ms"]) / (w.loc[key, "total_ms"])
        # épocas necesarias para amortizar la transferencia a la GPU:
        # E* = transfer_gpu / (t_ref_epoca - t_gpu_epoca), si la GPU es más rápida por época
        dt = r.loc[key, "ms_per_epoch"] - w.loc[key, "ms_per_epoch"]
        e_star = w.loc[key, "transfer_ms"] / dt if dt > 0 else float("inf")
        rows.append(dict(ref=ref, n=n, d=d, speedup_fit=s_fit, speedup_total=s_tot, epocas_equilibrio=e_star))
sp = pd.DataFrame(rows).sort_values(["ref", "d", "n"])
sp.to_csv(R / "tabla_speedup.csv", index=False)

# Punto de equilibrio en N: menor N con speedup_total > 1, por d y baseline
be = (sp[sp.speedup_total > 1].groupby(["ref", "d"])["n"].min().rename("n_equilibrio").reset_index())
be.to_csv(R / "tabla_equilibrio.csv", index=False)

# Gráficas
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for d, ls in zip(sorted(df.d.unique()), ["-", "--", ":", "-."] * 3):
    for impl, g in df[df.d == d].groupby("impl"):
        g = g.sort_values("n")
        axs[0].plot(g.n, g.ms_per_epoch, ls, marker="o", ms=3, label=f"{impl}, D={d}")
axs[0].set(xscale="log", yscale="log", xlabel="N (muestras)", ylabel="ms por época", title="Tiempo por época")
axs[0].legend(fontsize=5, ncol=2)
for (ref, d), g in sp.groupby(["ref", "d"]):
    g = g.sort_values("n")
    axs[1].plot(g.n, g.speedup_fit, marker="o", ms=3, label=f"vs {ref}, D={d}")
axs[1].axhline(1, color="k", lw=0.8)
axs[1].set(xscale="log", yscale="log", xlabel="N (muestras)", ylabel="S = T_ref / T_webgpu", title="Speedup (solo cómputo)")
axs[1].legend(fontsize=5, ncol=2)
fig.tight_layout()
fig.savefig(R / "figura_rendimiento.pdf")
fig.savefig(R / "figura_rendimiento.png", dpi=200)

print("== ms/época ==\n", main.round(4))
print("\n== speedup ==\n", sp.round(3).to_string(index=False))
print("\n== punto de equilibrio en N (cómputo + transferencia) ==\n", be.to_string(index=False))
