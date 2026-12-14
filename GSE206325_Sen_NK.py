"""Stream the GSE206325 GEO object and score only previously annotated tumor NK."""
import csv
import gzip
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, PermutationMethod

out = Path(__file__).resolve().parent
source = out.parent / "gse206_full.Rda.gz"
base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE206nnn/GSE206325/suppl/GSE206325_"

def table(name):
    with urlopen(base + name + ".csv.gz", timeout=60) as response:
        return list(csv.DictReader(filter(None, gzip.decompress(response.read()).decode().splitlines())))

def character_vector(data, offset):
    n, = struct.unpack_from(">I", data, offset)
    offset += 4
    for _ in range(n):
        flag, length = struct.unpack_from(">Ii", data, offset)
        assert flag & 255 == 9
        offset += 8
        yield data[offset:offset+max(length, 0)].decode("utf-8")
        offset += max(length, 0)

def read_exact(stream, size):
    block = stream.read(size)
    if len(block) != size:
        raise EOFError(f"Expected {size} bytes, got {len(block)}")
    return block

def skip(stream, size):
    while size:
        count = min(size, 16*1024*1024)
        read_exact(stream, count)
        size -= count

def gene_hits(features):
    u = "https://gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp?fileType=gmt&geneSetName=SAUL_SEN_MAYO"
    with urlopen(u, timeout=60) as response:
        gmt = response.read().decode().strip().split("\t")
    assert gmt[0] == "SAUL_SEN_MAYO" and len(gmt[2:]) == 124
    return np.isin(features, gmt[2:])

def classify(prefix):
    samples = {r["sample_ID"]: r for r in table("sample_annots_Liver_Treated_patients")}
    clusters = {r["cluster_ID"] for r in table("full_HCC_cluster_annotation")
                if r["group"] == "NK" and not r["exclude"]}
    selected = []
    for i, (s, c) in enumerate(zip(character_vector(prefix, 21733215),
                                   character_vector(prefix, 50882268), strict=True)):
        sample = samples.get(s)
        if sample and c in clusters and sample["tissue"] == "Tumor":
            group = sample["treatment_Resp"].removeprefix("anti-PD1_")
            if group in {"NR", "R"}:
                selected.append((i, sample["patient_ID"], group))
    with (out / "GSE206325_NK_by_patient.csv").open(newline="") as handle:
        old = {r["patient"]: int(r["NK_cells"]) for r in csv.DictReader(handle)}
    from collections import Counter
    assert Counter(p for _, p, _ in selected) == old
    return selected

def calculate_scores():
    assert source.stat().st_size == 2432328516
    with gzip.open(source, "rb") as outer, gzip.GzipFile(fileobj=outer, mode="rb") as stream:
        prefix = read_exact(stream, 100095531)
        assert prefix[-8:-4] == struct.pack(">I", 13)
        nnz, = struct.unpack_from(">I", prefix, len(prefix)-4)
        features = list(character_vector(prefix, 137371))
        selected = classify(prefix)
        hit = gene_hits(features)
        assert hit.sum() >= 80
        with TemporaryDirectory(dir=out.parent) as temporary:
            indices = Path(temporary) / "indices.bin"
            assert shutil.disk_usage(temporary).free > nnz*4 + 2**30
            print("Streaming matrix row indices to disk", flush=True)
            with indices.open("wb") as disk:
                remaining = nnz*4
                while remaining:
                    size = min(remaining, 16*1024*1024)
                    disk.write(read_exact(stream, size))
                    remaining -= size
            # In an R-serialized dgCMatrix the column pointers follow the row indices.
            head = read_exact(stream, 8)
            if head == b"\x00\x00\x04\x02\x00\x00\x00\x01":
                assert read_exact(stream, 9) == b"\x00\x04\x00\x09\x00\x00\x00\x01p"
            else:
                assert head[:4] == b"\x00\x00\x04\x02" and head[7] == 255
            flag, length = struct.unpack(">II", read_exact(stream, 8))
            assert (flag, length) == (13, 682512)
            pointers = np.frombuffer(read_exact(stream, length*4), dtype=">i4")
            assert pointers[0] == 0 and pointers[-1] == nnz and np.all(np.diff(pointers) >= 0)
            token = struct.pack(">II", 14, nnz)
            window = b""
            for _ in range(64):
                window += read_exact(stream, 2**20)
                offset = window.find(token)
                if offset >= 0:
                    remainder = window[offset+len(token):]
                    break
                window = window[-7:]
            else:
                raise ValueError("Could not locate sparse count values")
            row_index = np.memmap(indices, dtype=">i4", mode="r")
            cursor = 0
            result = []
            print("Scoring annotated tumor NK", flush=True)
            for i, pid, group in selected:
                start, stop = map(int, pointers[i:i+2])
                advance = start*8-cursor
                use = min(advance, len(remainder))
                remainder = remainder[use:]
                skip(stream, advance-use)
                size = (stop-start)*8
                use = min(size, len(remainder))
                raw = remainder[:use] + read_exact(stream, size-use)
                remainder = remainder[use:]
                cursor = stop*8
                values = np.frombuffer(raw, dtype=">f8")
                assert np.all(np.isfinite(values)) and np.all(values >= 0)
                match = hit[row_index[start:stop]]
                positive = values > 0
                values, match = values[positive], match[positive]
                from scipy.stats import rankdata
                n0 = len(hit) - len(values)
                r = rankdata(values) + n0
                zero_rank = (n0 + 1)/2
                h0 = int(hit.sum() - match.sum())
                mean_hit = ((r[match]**1.25).sum() + h0*zero_rank**1.25) / ((r[match]**.25).sum() + h0*zero_rank**.25)
                mean_other = (r[~match].sum() + (n0-h0)*zero_rank) / (~hit).sum()
                result.append((pid, group, mean_hit-mean_other))
            del row_index
    return result, int(hit.sum())

def output(records, matched):
    cut = np.quantile([r[2] for r in records], .9)
    rows = []
    for pid in sorted({r[0] for r in records}):
        patient = [r for r in records if r[0] == pid]
        group, = {r[1] for r in patient}
        score = np.array([r[2] for r in patient])
        rows.append((pid, group, len(score), int((score>=cut).sum()),
                     100*(score>=cut).mean(), np.median(score)))
    print(f"Matched genes: {matched}; threshold: {cut}", flush=True)
    with (out / "GSE206325_SenMayo_NK_by_patient.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient","response","NK_count","SenMayo_high_NK","high_percent_of_NK","median_ssGSEA_score"])
        writer.writerows(rows)
    plt.rcParams.update({"font.family":"Arial","font.size":6,"pdf.fonttype":42})
    for k, name, label in [(4,"high_percent","SenMayo-high NK (% of NK)"),(5,"score","Median NK SenMayo score")]:
        values = [[r[k] for r in rows if r[1] == g] for g in ("NR","R")]
        p = mannwhitneyu(*values, method=PermutationMethod(n_resamples=99999, random_state=2026)).pvalue
        print(name, [float(np.median(x)) for x in values], p, flush=True)
        fig, ax = plt.subplots(figsize=(2.05,2.15), layout="constrained")
        b = ax.boxplot(values, widths=.49, patch_artist=True, showfliers=False, medianprops={"color":"black"})
        rng = np.random.default_rng(20)
        for i,(box,c,x) in enumerate(zip(b["boxes"],["#E66101","#0072B2"],values),1):
            box.set_facecolor(c)
            ax.scatter(i+rng.uniform(-.1,.1,len(x)),x,c="black",s=8,linewidths=0,zorder=4)
        ax.set(xticks=[1,2],xticklabels=["NR (n=17)","R (n=7)"],ylabel=label,title=f"GSE206325\nP = {p:.3f}")
        ax.spines[["top","right"]].set_visible(False)
        for ext in ("pdf","png"):
            fig.savefig(out/f"GSE206325_SenMayo_NK_{name}.{ext}",dpi=600)

if __name__ == "__main__":
    output(*calculate_scores())

