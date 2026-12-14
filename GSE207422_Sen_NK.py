import csv,gzip,urllib.request
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata, permutation_test
root=Path(__file__).resolve().parent.parent
out=root/'outputs'
u='https://gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp?fileType=gmt&geneSetName=SAUL_SEN_MAYO'
with urllib.request.urlopen(u,timeout=20) as response:
 gmt=response.read().decode().strip().split('\t')
assert gmt[0]=='SAUL_SEN_MAYO' and len(gmt[2:])==124
signature=set(gmt[2:])
path=root/'gse207_python.gz'
markers='NKG7 GNLY KLRD1 NCR1 NCAM1 CD3D CD3E CD3G TRAC MS4A1 CD79A LST1 LYZ EPCAM'.split()
g={}
with gzip.open(path,'rt') as f:
 cells=f.readline().rstrip().split('\t')[1:]
 for line in f:
  gene,_,rest=line.partition('\t')
  if gene in markers:g[gene]=np.fromstring(rest,sep='\t',dtype=int)
  if len(g)==len(markers):break
nk=(g['NKG7']>0)&((g['GNLY']>0)|(g['KLRD1']>0)|(g['NCR1']>0)|(g['NCAM1']>0))
for gene in markers[5:]:nk &= g[gene]==0
idx=np.flatnonzero(nk)
assert len(idx)==1101
features=[]; data=[]
with gzip.open(path,'rb') as f:
 next(f)
 for line in f:
  fields=line.split(b'\t')
  features.append(fields[0].decode())
  data.append(np.fromiter((int(fields[i+1]) for i in idx),dtype=np.int32,count=len(idx)))
assert len(features)==len(set(features))
hit=np.array([name in signature for name in features])
print('coverage',int(hit.sum()),len(features),flush=True)
scores=[]
# Integrated ssGSEA running sum, weighting hits by rank^0.25.
# Average ranks give tied counts a common position, including zero counts.
matrix=np.array(data)
for vector in matrix.T:
 ranks=rankdata(vector,method='average')
 scores.append(np.average(ranks[hit],weights=ranks[hit]**.25)-ranks[~hit].mean())
scores=np.asarray(scores)
cutoff=np.quantile(scores,.90)
high=scores>=cutoff
sample=np.array([cells[i].rsplit('_',1)[0].split('immune')[-1] for i in idx])
with (out/'GSE207422_NK_by_patient.csv').open() as f:
 meta=list(csv.DictReader(f))
rows=[]
for row in meta:
 pid=row['patient']; mask=sample==pid[1:]
 assert mask.sum()==int(row['marker_defined_NK'])
 rows.append([pid,row['time'],int(mask.sum()),int(high[mask].sum()),100*high[mask].mean(),np.median(scores[mask])])
with (out/'GSE207422_SenMayo_NK_by_patient.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['patient','time','NK_count','SenMayo_high_NK','high_percent_of_NK','median_ssGSEA_score']);w.writerows(rows)
print('threshold',cutoff,'high',high.sum(),flush=True)
plt.rcParams.update({'font.family':'Arial','font.size':6,'pdf.fonttype':42})
for k,name,label in [(4,'high_percent','SenMayo-high NK (% of NK)'),(5,'score','Median NK SenMayo score')]:
 vals=[[r[k] for r in rows if r[1]==t] for t in ('Pre','Post')]
 # Exact permutation test of the Mann–Whitney rank statistic, including ties.
 from scipy.stats import mannwhitneyu, PermutationMethod
 p=mannwhitneyu(*vals,method=PermutationMethod(n_resamples=np.inf)).pvalue
 print(name,p,[(len(x),np.percentile(x,[25,50,75])) for x in vals],flush=True)
 fig,ax=plt.subplots(figsize=(2.05,2.15),layout='constrained')
 b=ax.boxplot(vals,widths=.49,patch_artist=True,showfliers=False,medianprops={'color':'black'})
 rng=np.random.default_rng(20)
 for i,(box,c,x) in enumerate(zip(b['boxes'],['#E66101','#0072B2'],vals),1):
  box.set_facecolor(c);ax.scatter(i+rng.uniform(-.1,.1,len(x)),x,c='black',s=8,linewidths=0,zorder=4)
 ax.set(xticks=[1,2],xticklabels=['Pre (n=3)','Post (n=12)'],ylabel=label,title=f'GSE207422\nP = {p:.3f}')
 ax.spines[['top','right']].set_visible(False)
 for ext in ('pdf','png'):fig.savefig(out/f'GSE207422_SenMayo_NK_{name}.{ext}',dpi=600)
