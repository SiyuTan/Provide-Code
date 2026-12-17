"""Patient-level SenMayo-high NK correlations, GSE206325 and GSE207422.

Keep both scripts together. Python 3.12. Install numpy pandas scipy==1.18.1 matplotlib pillow.
Run in a working directory containing GSE206325_SenMayo_NK_by_patient.csv
and GSE207422_SenMayo_NK_by_patient.csv from the two Sen_NK scripts.
1. python Responder-DC-T.py hcc PATH_TO_GEO_DIRECTORY
   Supply the original double-gzipped SCE object and the cluster annotation
   and treated liver sample annotation .csv.gz files under their GEO names.
   The parser is specific to this serialization. Allow 6 GB of scratch space.
2. python Pre-Post-DC-T.py lung PATH_TO_GZIPPED_TAB_COUNTS
   Use the same GSE207422 count matrix as the NK script (gse207_python.gz).
3. python Responder-DC-T.py plot
   Uses HCC_scores.csv and Lung_scores.csv from steps 1 and 2.

Average log1p counts per 10,000 over signature genes per cell, then over
cells per patient. Lung lineages are marker-inferred proxies. Each patient
contributes one point. Two-sided permutation tests use absolute Spearman rho.
BH adjustment separately across overall and subgroup analyses. Lines are
descriptive least-squares fits. Pretreatment n=3 is descriptive only.
"""
import sys
import matplotlib
matplotlib.use("Agg")

if sys.argv[1:2]==["hcc"]:
    """Stream the GSE206325 GEO object and score annotated tumor CD8 and DC cells."""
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

    out = Path.cwd()
    base=Path(sys.argv[2])
    source=next(base.glob('GSE206325_data_SingleCellExperiment_object.Rda.gz'))
    def table(name):
        with gzip.open(base/('GSE206325_'+name+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
    genes={'CD8':'PDCD1 LAG3 HAVCR2 TIGIT TOX ENTPD1 CTLA4 CXCL13'.split(),'DC':'CCR7 LAMP3 CD83 CD80 CD86 IL12B CCL19 CCL22'.split()}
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

    def classify(prefix):
        samples = {r["sample_ID"]: r for r in table("sample_annots_Liver_Treated_patients")}
        clusters = {r["cluster_ID"]:r["type"] for r in table("full_HCC_cluster_annotation")
                    if r["type"] in ("NK","CD8","DC") and not r["exclude"]}
        selected = []
        for i, (s, c) in enumerate(zip(character_vector(prefix, 21733215),
                                       character_vector(prefix, 50882268), strict=True)):
            sample = samples.get(s)
            if sample and c in clusters and sample["tissue"] == "Tumor":
                group = sample["treatment_Resp"].removeprefix("anti-PD1_")
                if group in {"NR", "R"}:
                    selected.append((i, sample["patient_ID"], group,clusters[c],s))
        from collections import Counter
        old={r['patient']:(r['response'],int(r['NK_count'])) for r in csv.DictReader(open('GSE206325_SenMayo_NK_by_patient.csv'))}
        assert Counter(p for _,p,g,t,s in selected if t=='NK')=={p:v[1] for p,v in old.items()}
        assert all(old[p][0]==g for _,p,g,t,s in selected)
        return [x for x in selected if x[3]!='NK']

    def calculate_scores():
        assert source.stat().st_size == 2432328516
        with gzip.open(source, "rb") as outer, gzip.GzipFile(fileobj=outer, mode="rb") as stream:
            prefix = read_exact(stream, 100095531)
            assert prefix[-8:-4] == struct.pack(">I", 13)
            nnz, = struct.unpack_from(">I", prefix, len(prefix)-4)
            features = list(character_vector(prefix, 137371))
            selected = classify(prefix)
            hit={k:np.isin(features,v) for k,v in genes.items()}
            assert all(hit[k].sum()==len(v) for k,v in genes.items())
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
                print("Scoring CD8/DC", flush=True)
                for i,pid,group,t,s in selected:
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
                    mask=hit[t][row_index[start:stop]]
                    if values.sum()>0:result.append((pid,group,s,t,np.log1p(values[mask]*10000/values.sum()).sum()/len(genes[t])))
                del row_index
        import pandas as pd
        d=pd.DataFrame(result,columns=['patient','group','sample','type','score'])
        d.groupby(['patient','group','sample','type']).score.agg(['size','mean']).to_csv('HCC_samples.csv')
        d.groupby(['patient','group','type']).score.agg(['size','mean']).to_csv('HCC_scores.csv')
    calculate_scores()

    sys.exit(0)

if sys.argv[1:2]==["plot"]:
    import pandas as pd,numpy as np,matplotlib.pyplot as plt,itertools
    from scipy.stats import rankdata,false_discovery_control,mannwhitneyu,PermutationMethod
    rng=np.random.default_rng(20261217)
    plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    X='high_percent_of_NK'
    D=[]
    for code,key,site in [('206325','response','HCC'),('207422','time','Lung')]:
     d=pd.read_csv('GSE'+code+'_SenMayo_NK_by_patient.csv',dtype=str).rename(columns={key:'group'})
     d[X]=d[X].astype(float)
     assert np.allclose(d[X],100*d.SenMayo_high_NK.astype(int)/d.NK_count.astype(int))
     s=pd.read_csv(site+'_scores.csv',dtype={'patient':str})
     for k in ['CD8','DC']:
      v=s[s.type==k].drop(columns='type').rename(columns={'mean':k,'size':k+'_cells'})
      d=d.merge(v,validate='1:1')
     if site=='Lung':
      assert d.group.value_counts().to_dict()=={'Pre':3,'Post':12}
     else:assert d.group.value_counts().to_dict()=={'R':7,'NR':17}
     d['cohort']=code;D.append(d)
    pd.concat(D).to_csv('Patients.csv',index=False)
    colors={'NR':'#bc5034','R':'#157296','Pre':'#965cb0','Post':'#008478'}
    def corr(d,k):
     x,y=[rankdata(d[c]) for c in [X,k]]
     x-=x.mean();y-=y.mean();n=len(d)
     if n<5:return [n,np.nan,np.nan,'descriptive only']
     stat=x@y
     if n<=8:
      z=y[np.array(list(itertools.permutations(range(n))))]@x
      p=np.mean(abs(z)>=abs(stat));method='exact'
     else:
      z=rng.permuted(np.tile(y,(99999,1)),axis=1)@x
      p=(1+sum(abs(z)>=abs(stat)))/100000;method='Monte Carlo'
     return [n,stat/np.linalg.norm(x)/np.linalg.norm(y),p,method]
    records=[]
    for d in D:
     for group in ['All',*d.group.unique()]:
      t=d if group=='All' else d[d.group==group]
      for k in ['CD8','DC']:
       records.append([d.cohort.iloc[0],group,k,*corr(t,k)])
      # Preserve the original random stream: two auxiliary score permutations
      # followed each eligible lung group in the original sensitivity run.
      if d is D[1] and len(t)>8 and group=='All':
       for _ in range(2): rng.permuted(np.tile(np.arange(len(t),dtype=float),(99999,1)),axis=1)
    r=pd.DataFrame(records,columns=['cohort','group','endpoint','n','rho','P','method'])
    for ix in [r.group.eq('All'),r.group.ne('All')]:
     mask=ix&r.P.notna()&r.endpoint.isin(['CD8','DC'])
     r.loc[mask,'FDR']=false_discovery_control(r.loc[mask,'P'])
    r.to_csv('Spearman.csv',index=False);print(r.round(4).to_string(index=False))

    import pandas as pd,numpy as np, matplotlib.pyplot as plt
    from pathlib import Path
    from PIL import Image
    o=Path('R3_panels');o.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1})
    d=pd.read_csv('Patients.csv').query('cohort==206325')
    r=pd.read_csv('Spearman.csv').query('cohort==206325')
    both=plt.figure(figsize=(6.5,5.5))
    for i,(g,c,title) in enumerate([('NR','#be5235','Non-responders'),('R','#116f9b','Responders')]):
     v=d[d.group==g]
     assert len(v)==v.patient.nunique()==[17,7][i]
     for j,k in enumerate(['CD8','DC']):
      f=plt.figure(figsize=(3.25,2.75))
      key='ABCD'[2*i+j]
      x=v.high_percent_of_NK;y=v[k];xx=np.linspace(x.min(),x.max())
      b=r[(r.group==g)&(r.endpoint==k)].iloc[0]
      assert abs(x.corr(y,method='spearman')-b.rho)<1e-8
      for ax in [f.add_axes([.21,.21,.75,.65]),both.add_axes([(.21+j)/2,(1.21-i)/2,.375,.325])]:
       ax.plot(xx,np.polyval(np.polyfit(x,y,1),xx),color=c,lw=1.6,zorder=1)
       ax.scatter(x,y,s=36,color=c,edgecolor='white',lw=.55,zorder=2)
       ax.set(xlim=(0,24),xticks=range(0,25,5),ylim=(0,[1.3,.7][j]),xlabel='SenMayo-high NK cells (% of NK)',ylabel=['CD8 dysfunction score','DC maturation score'][j])
       ax.set_title(f'{title} (n = {len(v)})',color=c,weight='bold',fontsize=11,pad=8)
       ax.text(.04,.9,f'ρ = {b.rho:.3f}     P = {b.P:.3f}',transform=ax.transAxes)
      both.text(.015+j*.5,.949-i*.5,key,weight='bold',fontsize=14)
      for ext in ['pdf','svg','png','tiff']:
       name=o/f'R3{key}_{g}_{k}.{ext}'
       f.savefig(name,dpi=600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
       if ext=='tiff': assert Image.open(name).size==(1950,1650)
      plt.close(f)
    both.savefig(o/'R3_combined.pdf')
    both.savefig(o/'R3_preview.png',dpi=120)

    import runpy
    runpy.run_path(str(Path(__file__).with_name("Pre-Post-DC-T.py")), run_name="lung_panels")
    sys.exit(0)
raise SystemExit(__doc__)
