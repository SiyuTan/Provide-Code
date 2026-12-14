"""Plot the GSE207422 NK proportion panel from the adjacent patient CSV."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

folder = Path(__file__).resolve().parent
with (folder / "GSE207422_NK_by_patient.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))

groups = ("Pre", "Post")
values = [[float(row["NK_percent"]) for row in rows if row["time"] == group]
          for group in groups]
p = mannwhitneyu(*values, alternative="two-sided", method="exact").pvalue

plt.rcParams.update({"font.family": "Arial", "font.size": 6,
                     "axes.titlesize": 6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(2.05, 2.15), layout="constrained")
boxes = ax.boxplot(values, widths=0.49, showfliers=False, patch_artist=True,
                   medianprops={"color": "black"})
rng = np.random.default_rng(20)
for i, (box, color, group_values) in enumerate(
        zip(boxes["boxes"], ("#E66101", "#0072B2"), values), start=1):
    box.set_facecolor(color)
    x = i + rng.uniform(-0.12, 0.12, len(group_values))
    ax.scatter(x, group_values, color="black", s=8, linewidths=0, zorder=4)

y = max(map(max, values)) * 1.12
ax.plot([1, 1, 2, 2], [0.96*y, y, y, 0.96*y], color="black", lw=0.7)
ax.text(1.5, y*1.03, f"P = {p:.3f}", ha="center")
ax.set(xticks=[1, 2], xticklabels=[f"{g} (n={len(v)})" for g, v in zip(groups, values)],
       ylim=(0, y*1.16), ylabel="NK among captured cells (%)", title="GSE207422")
ax.spines[["top", "right"]].set_visible(False)
for extension in ("png", "pdf"):
    fig.savefig(folder / f"GSE207422_NK_proportion.{extension}", dpi=600)
