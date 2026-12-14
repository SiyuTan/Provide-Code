"""Run: python GSE206325_NK.py [--prefix /path/to/gse_prefix.bin]
Requires numpy, scipy and matplotlib. Without a local prefix, streams GEO data.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import struct
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE206nnn/GSE206325/suppl/GSE206325_"

def read_table(name):
    with urlopen(BASE + name + ".csv.gz", timeout=60) as response:
        lines = gzip.decompress(response.read()).decode().splitlines()
    return list(csv.DictReader(filter(None, lines)))

def vector(data, offset):
    size = struct.unpack_from(">I", data, offset)[0]
    offset += 4
    for _ in range(size):
        flag, length = struct.unpack_from(">Ii", data, offset)
        if flag & 255 != 9:
            raise ValueError("Unexpected R character vector format")
        offset += 8
        end = offset + max(0, length)
        yield data[offset:end].decode()
        offset = end

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    if args.prefix:
        data = args.prefix.read_bytes()
    else:
        with urlopen(BASE + "data_SingleCellExperiment_object.Rda.gz", timeout=60) as response:
            with gzip.GzipFile(fileobj=response) as outer:
                with gzip.GzipFile(fileobj=outer, mode="rb") as inner:
                    data = inner.read(100_000_000)
    # XDR offsets are specific to this GEO release. Check field names and barcode alignment.
    if b"cell_to_sample_ID" not in data[99_909_900:99_910_050] or b"cell_to_cluster" not in data[99_909_900:99_910_050]:
        raise ValueError("Unexpected GEO object layout")
    barcodes = [vector(data, offset) for offset in (674804, 29823889, 57793194, 78851573)]
    for entries in zip(*barcodes, strict=True):
        if len(set(entries)) != 1:
            raise ValueError("Cell barcodes are out of order")

    samples = {r["sample_ID"]: r for r in read_table("sample_annots_Liver_Treated_patients")}
    clusters = {r["cluster_ID"]: r for r in read_table("full_HCC_cluster_annotation")}
    counts = defaultdict(Counter)
    for sample_id, cluster_id in zip(vector(data, 21733215), vector(data, 50882268), strict=True):
        sample, cluster = samples.get(sample_id), clusters.get(cluster_id)
        if not sample or not cluster or sample["tissue"] != "Tumor":
            continue
        if cluster["compartment"] not in {"Lymphoid", "Myeloid"} or cluster["exclude"]:
            continue
        group = sample["treatment_Resp"].removeprefix("anti-PD1_")
        if group not in {"NR", "R"}:
            continue
        patient = counts[sample["patient_ID"], group]
        patient["immune"] += 1
        patient["NK"] += cluster["group"] == "NK"

    rows = [(pid, group, v["NK"], v["immune"], 100*v["NK"]/v["immune"])
            for (pid, group), v in sorted(counts.items())]
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("Conflicting patient response labels")
    out = Path(__file__).resolve().parent
    with (out / "GSE206325_NK_by_patient.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient", "response", "NK_cells", "immune_cells", "NK_percent"])
        writer.writerows(rows)

    groups = ("NR", "R")
    values = [[r[4] for r in rows if r[1] == group] for group in groups]
    p = mannwhitneyu(*values, alternative="two-sided", method="asymptotic").pvalue
    print([(group, len(x), np.median(x)) for group, x in zip(groups, values)], "P =", p)
    plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(2.05, 2.15), layout="constrained")
    boxes = ax.boxplot(values, widths=.49, patch_artist=True, showfliers=False,
                       medianprops={"color": "black"})
    rng = np.random.default_rng(20)
    for i, (box, color, x) in enumerate(zip(boxes["boxes"], ["#E66101", "#0072B2"], values), 1):
        box.set_facecolor(color)
        ax.scatter(i + rng.uniform(-.12, .12, len(x)), x, c="black", s=8, zorder=4, linewidths=0)
    y = max(map(max, values)) * 1.12
    ax.plot([1, 1, 2, 2], [y*.96, y, y, y*.96], color="black", lw=.7)
    ax.text(1.5, y*1.03, f"P = {p:.3g}", ha="center")
    ax.set(xticks=[1, 2], xticklabels=[f"{g} (n={len(x)})" for g, x in zip(groups, values)],
           ylim=(0, y*1.16), ylabel="NK cells among immune cells (%)", title="GSE206325")
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"GSE206325_NK_NR_vs_R.{ext}", dpi=600)

if __name__ == "__main__":
    main()
