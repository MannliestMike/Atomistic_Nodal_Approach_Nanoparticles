"""Rerun the final stage of cube.ipynb (cells 56-66) on the shipped df_particle_border.csv.

Steps: temperature jump dT at each surface node -> heat flux projected on the
temperature gradient -> per-node conductance G = J.n / dT / V -> group nodes by radial
distance and coordination number -> plot, plus arithmetic and harmonic mean of G.

Usage: python run_conductance.py [path/to/df_particle_border.csv]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from uncertainties import unumpy

path = sys.argv[1] if len(sys.argv) > 1 else "df_particle_border.csv"

# The file is a LAMMPS/OVITO dump: 8 header lines, then "ITEM: ATOMS <names>", then data.
with open(path) as f:
    header = [next(f) for _ in range(9)]
names = header[8].split()[2:]
df = pd.read_csv(path, sep=r"\s+", skiprows=9, header=None, names=names)
print(f"Loaded {len(df)} surface nodes from {path}")

stored = df[["dt", "rflux_dt", "g_dt"]].copy()

# Temperature discontinuity: NP node temperature minus local (KD-tree averaged) fluid temperature
df["dt"] = df.temp - df.fluid_temp

# Heat flux (fx, fy, fz) projected on the temperature gradient direction (Displacement*)
grad = df[["DisplacementX", "DisplacementY", "DisplacementZ"]].values
flux = df[["fx", "fy", "fz"]].values
df["dis_norm"] = np.linalg.norm(grad, axis=1)
df["rflux_dt"] = np.sum(flux * grad, axis=1) / df.dis_norm

# Per-node conductance, normalised by the node's Voronoi volume
df["g_dt"] = df.rflux_dt / df.dt / df.volume

for col in ["dt", "rflux_dt", "g_dt"]:
    print(f"  max |recomputed - stored| for {col}: {np.max(np.abs(df[col] - stored[col])):.2e}")

# Group equivalent sites by radial distance and coordination number
df["r"] = np.sqrt(df.vx**2 + df.vy**2 + df.vz**2)
df["r_round"] = df.r.round(2)
g = df.groupby(["r_round", "Coordination"])
mean = g.mean().reset_index()
std = g.std().reset_index()
mean["size"] = g.size().values

print("\nCoordination numbers present:", sorted(df.Coordination.unique()))
print("Mean coordination:", round(df.Coordination.mean(), 3))
print("\nMean conductance by coordination number (G*, LJ units):")
print(df.groupby("Coordination").g_dt.agg(["count", "mean", "std"]).round(4).to_string())

# Area-weighted averages over site groups, propagating the group standard deviations
std_g = std.g_dt.fillna(0).values
G = unumpy.uarray(mean.g_dt.values, std_g)
total = mean["size"].sum()
print("\nHarmonic mean G*:  ", total / np.sum(mean["size"].values / G))
print("Arithmetic mean G*:", np.sum(mean["size"].values * G) / total)

# Plot: conductance against radial distance, coloured by coordination number
fig, ax = plt.subplots(figsize=(5, 5))
for cn, color in zip([3, 5, 8], ["maroon", "red", "blue"]):
    m = mean.Coordination == cn
    ax.errorbar(mean.r_round[m], mean.g_dt[m], yerr=std.g_dt[m], ls="", color="black",
                capsize=0.5, alpha=0.5)
    ax.scatter(mean.r_round[m], mean.g_dt[m], c=color, label=f"CN {cn}")
lo, hi = mean.r_round.min() - 0.2, mean.r_round.max() + 0.2
for val, lab, c in [(0.541, "(111) Facet", "purple"), (0.853, "(110) Facet", "green"),
                    (0.594, "(100) Facet", "blue")]:
    ax.plot([lo, hi], [val, val], lw=2, alpha=0.5, ls="--", label=lab, c=c)
ax.set_xlabel("Radial Distance / R*", fontweight="bold")
ax.set_ylabel("Conductance / G*", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left")
fig.savefig("Radial_Conductance_cube.png", bbox_inches="tight", dpi=200)
print("\nSaved plot to Radial_Conductance_cube.png")
