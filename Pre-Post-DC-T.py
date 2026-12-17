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

if sys.argv[1:2]==["lung"]:
    import gzip,sys,numpy as np,pandas as pd
    genes={'CD8':'PDCD1 LAG3 HAVCR2 TIGIT TOX ENTPD1 CTLA4 CXCL13'.split(),'DC':'CCR7 LAMP3 CD83 CD80 CD86 IL12B CCL19 CCL22'.split()}
    markers='CD3D CD3E CD3G TRAC CD8A CD8B CD1C CLEC10A FCER1A CLEC9A XCR1 HLA-DRA CD74 CD14 S100A8 CD79A MS4A1 LAMP3 CCR7'.split()
    keep=set(markers+genes['CD8']+genes['DC'])
    with gzip.open(sys.argv[2],'rb') as f:
     ids=np.array(['P'+x.rsplit('_',1)[0].split('immune')[-1] for x in next(f).decode().rstrip().split('\t')[1:]])
     lib=np.zeros(len(ids));g={}
     for line in f:
      name,_,v=line.partition(b'\t'); name=name.decode()
      vec=np.fromstring(v,dtype=int,sep='\t')
      assert len(vec)==len(ids)
      lib+=vec
      if name in keep:g[name]=vec
    def pos(names):return sum(g[x] for x in names.split())>0
    T=pos('CD3D CD3E CD3G TRAC')
    m={'CD8':T & pos('CD8A CD8B'),'DC':~T & ~pos('CD14 S100A8 CD79A MS4A1') & pos('HLA-DRA CD74') & (pos('CD1C CLEC10A FCER1A CLEC9A XCR1') | (pos('LAMP3') & pos('CCR7')))}
    rows=[]
    for k,mask in m.items():
     score=np.mean([np.log1p(10000*g[x][mask]/lib[mask]) for x in genes[k]],axis=0)
     rows.extend(zip(ids[mask],[k]*len(score),score))
    d=pd.DataFrame(rows,columns=['patient','type','score'])
    d.groupby(['patient','type']).score.agg(['size','mean']).to_csv('Lung_scores.csv')

    sys.exit(0)

if __name__=="lung_panels" or sys.argv[1:2]==["plot"]:
    import pandas as pd,numpy as np, matplotlib.pyplot as plt
    from pathlib import Path
    from PIL import Image
    o=Path('GSE207422_panels');o.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1})
    d=pd.read_csv('Patients.csv').query('cohort==207422')
    r=pd.read_csv('Spearman.csv').query('cohort==207422')
    both=plt.figure(figsize=(6.5,5.5))
    for i,(g,c,title) in enumerate([('Pre','#be5235','Pre-treatment'),('Post','#116f9b','Post-treatment')]):
     v=d[d.group==g]
     assert len(v)==v.patient.nunique()==[3,12][i]
     for j,k in enumerate(['CD8','DC']):
      f=plt.figure(figsize=(3.25,2.75))
      key='ABCD'[2*i+j]
      x=v.high_percent_of_NK;y=v[k];xx=np.linspace(x.min(),x.max())
      b=r[(r.group==g)&(r.endpoint==k)].iloc[0]
      if i:assert abs(x.corr(y,method='spearman')-b.rho)<1e-8
      for ax in [f.add_axes([.21,.21,.75,.65]),both.add_axes([(.21+j)/2,(1.21-i)/2,.375,.325])]:
       if i:ax.plot(xx,np.polyval(np.polyfit(x,y,1),xx),color=c,lw=1.6,zorder=1)
       ax.scatter(x,y,s=36,color=c,edgecolor='white',lw=.55,zorder=2)
       ax.set(xlim=(-2,37),xticks=range(0,36,5),ylim=(0,[1.3,.95][j]),xlabel='SenMayo-high NK cells (% of NK)',ylabel=['CD8-like dysfunction score','DC-like maturation score'][j])
       ax.set_title(f'{title} (n = {len(v)})',color=c,weight='bold',fontsize=11,pad=8)
       ax.text(.04,.9,'Descriptive only' if not i else f'ρ = {b.rho:.3f}     P = {b.P:.3f}',transform=ax.transAxes)
      both.text(.015+j*.5,.949-i*.5,key,weight='bold',fontsize=14)
      for ext in ['pdf','svg','png','tiff']:
       name=o/f'GSE207422{key}_{g}_{k}.{ext}'
       f.savefig(name,dpi=600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
       if ext=='tiff': assert Image.open(name).size==(1950,1650)
      plt.close(f)
    both.savefig(o/'GSE207422_combined.pdf')
    both.savefig(o/'GSE207422_preview.png',dpi=120)

    sys.exit(0)
raise SystemExit(__doc__)
