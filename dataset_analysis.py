from pathlib import Path
from collections import defaultdict
import hashlib, json, random
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import dctn
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RImage, Table, TableStyle, PageBreak

HERE=Path(__file__).resolve().parent
BASE=HERE.parent if HERE.name=='Dataset_Analysis_Results' else HERE
DATA=BASE/'archive (4)'/'OS Collected Data'
OUT=HERE if HERE.name=='Dataset_Analysis_Results' else BASE/'Dataset_Analysis_Results'
OUT.mkdir(exist_ok=True)
CLASSES=['Normal','Osteopenia','Osteoporosis']; SEED=20261208
EXTS={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp','.gif'}
if not DATA.is_dir() or any(not (DATA/c).is_dir() for c in CLASSES): raise FileNotFoundError(DATA)
sns.set_theme(style='whitegrid')
files=[(c,p) for c in CLASSES for p in sorted((DATA/c).rglob('*')) if p.is_file()]
rows=[]; errors=[]; inventory=[]; sha_groups=defaultdict(list); ph=[]
def p_hash(im):
    a=np.asarray(ImageOps.grayscale(im).resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
    d=dctn(a,type=2,norm='ortho')[:8,:8]; med=np.median(d.ravel()[1:])
    return ''.join('1' if x>med else '0' for x in d.ravel())
for c,p in files:
    ext=p.suffix.lower(); rel=str(p.relative_to(DATA)); inventory.append({'class':c,'filename':rel,'extension':ext or '[none]','supported':ext in EXTS,'size_bytes':p.stat().st_size})
    if ext not in EXTS: continue
    try:
        with Image.open(p) as im: im.verify()
        with Image.open(p) as im:
            im.load(); w,h=im.size
            if w<=0 or h<=0: raise ValueError(f'invalid dimensions {w}x{h}')
            gray=ImageOps.grayscale(im); a=np.asarray(gray,dtype=np.float32)
            sha=hashlib.sha256(p.read_bytes()).hexdigest()
            r={'class':c,'filename':rel,'width':w,'height':h,'aspect_ratio':w/h,'mode':im.mode,'format':im.format,'extension':ext,'file_size_bytes':p.stat().st_size,'file_size_kb':p.stat().st_size/1024,'brightness_mean':float(a.mean()),'contrast_std':float(a.std()),'sharpness_edge_variance':float(np.asarray(gray.filter(ImageFilter.FIND_EDGES),dtype=np.float32).var()),'sha256':sha}
            rows.append(r); sha_groups[sha].append(r); ph.append((c,rel,p_hash(im)))
    except Exception as e: errors.append({'class':c,'filename':rel,'error':f'{type(e).__name__}: {e}'})
md=pd.DataFrame(rows); inv=pd.DataFrame(inventory); bad=pd.DataFrame(errors,columns=['class','filename','error'])
md.to_csv(OUT/'image_metadata.csv',index=False); bad.to_csv(OUT/'corrupted_images.csv',index=False)
inv.to_csv(OUT/'dataset_files.csv',index=False)
counts=md.groupby('class').size().reindex(CLASSES,fill_value=0); total=len(md); nfiles=len(files)
def finish(name): plt.tight_layout(); plt.savefig(OUT/name,dpi=180,bbox_inches='tight',facecolor='white'); plt.close()
plt.figure(figsize=(8,5)); ax=sns.barplot(x=counts.index,y=counts.values,color='#4472a3')
for i,v in enumerate(counts.values): ax.text(i,v+max(counts.values)*.02,f'{v} ({v/max(total,1):.1%})',ha='center')
ax.set(title='Valid X-ray images by class',xlabel='Class',ylabel='Images'); ax.set_ylim(0,max(counts.values)*1.18); finish('class_distribution.png')
formats=md['format'].fillna('Unknown').str.upper().value_counts().sort_index() if total else pd.Series(dtype=int)
ext_observed=md['extension'].str.upper().value_counts().sort_index() if total else pd.Series(dtype=int)
ext_counts=ext_observed.reindex(['.JPG','.JPEG','.PNG','.BMP'],fill_value=0)
ext_counts=pd.concat([ext_counts,ext_observed[~ext_observed.index.isin(ext_counts.index)]])
format_rows=[{'representation':'decoded format','format':k,'count':int(v),'percent':100*v/max(total,1)} for k,v in formats.items()]
format_rows += [{'representation':'filename extension','format':k,'count':int(v),'percent':100*v/max(total,1)} for k,v in ext_counts.items()]
pd.DataFrame(format_rows,columns=['representation','format','count','percent']).to_csv(OUT/'image_format_distribution.csv',index=False)
plt.figure(figsize=(8,4)); ax=sns.barplot(x=ext_counts.index,y=ext_counts.values,color='#65a765')
for i,v in enumerate(ext_counts.values): ax.text(i,v+max(ext_counts.values)*.02,f'{v} ({v/max(total,1):.1%})',ha='center')
ax.set(title='Image filename extensions',xlabel='Extension',ylabel='Images'); finish('image_format_distribution.png')
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for ax,col,title in zip(axs,['width','height'],['Width distribution (px)','Height distribution (px)']): sns.histplot(data=md,x=col,hue='class',element='step',common_norm=False,ax=ax); ax.set_title(title)
fig.tight_layout(); fig.savefig(OUT/'image_dimension_analysis.png',dpi=180,bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(14,4.5))
for ax,col,title in zip(axs,['brightness_mean','contrast_std','sharpness_edge_variance'],['Brightness','Contrast','Edge sharpness']): sns.boxplot(data=md,x='class',y=col,ax=ax,color='#a8c9df'); ax.tick_params(axis='x',rotation=20); ax.set_title(title)
fig.tight_layout(); fig.savefig(OUT/'image_quality_analysis.png',dpi=180,bbox_inches='tight'); plt.close(fig)
dim=[]
for c in CLASSES:
 for col in ['width','height']:
  x=md.loc[md['class']==c,col]
  dim.append({'class':c,'dimension':col,'n':len(x),'min':x.min(),'max':x.max(),'mean':x.mean(),'median':x.median()})
ds=pd.DataFrame(dim); ds.to_csv(OUT/'image_dimension_statistics.csv',index=False)
dups=[]
for sha,g in sha_groups.items():
 if len(g)>1:
  labs=sorted({r['class'] for r in g})
  for r in g: dups.append({'type':'exact_sha256','class':r['class'],'filename':r['filename'],'sha256':sha,'group_file_count':len(g),'classes_in_group':';'.join(labs),'cross_class':len(labs)>1,'distance_bits':''})
if ph:
 hashes=np.array([int(x[2],2) for x in ph],dtype=np.uint64)
 byte_lut=np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
 for i,(c1,f1,_) in enumerate(ph[:-1]):
  xor=hashes[i+1:] ^ hashes[i]
  bytes_view=xor.view(np.uint8).reshape(-1,8)
  distances=byte_lut[bytes_view].sum(axis=1)
  for off in np.flatnonzero(distances<=5):
   c2,f2,_=ph[i+1+int(off)]; d=int(distances[off])
   dups.append({'type':'perceptual_phash_candidate','class':f'{c1};{c2}','filename':f'{f1} | {f2}','sha256':'','group_file_count':2,'classes_in_group':f'{c1};{c2}','cross_class':c1!=c2,'distance_bits':d})
pd.DataFrame(dups,columns=['type','class','filename','sha256','group_file_count','classes_in_group','cross_class','distance_bits']).to_csv(OUT/'duplicate_images.csv',index=False)
exact_extra=sum(len(g)-1 for g in sha_groups.values() if len(g)>1); exact_cross=sum(1 for g in sha_groups.values() if len(g)>1 and len({r['class'] for r in g})>1); phn=sum(d['type']=='perceptual_phash_candidate' for d in dups)
fig,axs=plt.subplots(3,10,figsize=(20,10))
for ri,c in enumerate(CLASSES):
 cand=[r for r in rows if r['class']==c]; chosen=random.Random(SEED+ri).sample(cand,min(10,len(cand)))
 for j,ax in enumerate(axs[ri]):
  ax.axis('off')
  if j<len(chosen):
   r=chosen[j]
   with Image.open(DATA/r['filename']) as im: ax.imshow(im.convert('RGB'))
   ax.set_title(f"{c}\n{Path(r['filename']).name}\n{r['width']}x{r['height']}",fontsize=7)
fig.suptitle('Deterministic random samples (seed 20261208; aspect ratio preserved)'); fig.subplots_adjust(top=.92,wspace=.12,hspace=.25); fig.savefig(OUT/'sample_images.png',dpi=180,bbox_inches='tight'); plt.close(fig)
fmt_text=', '.join(f'{k}: {v} ({v/max(total,1):.1%})' for k,v in formats.items())+'; extensions: '+', '.join(f'{k}: {v} ({v/max(total,1):.1%})' for k,v in ext_counts.items())
quality=[]
for c in CLASSES:
 x=md[md['class']==c]
 quality.append(f"{c}: n={len(x)}, mean brightness={x.brightness_mean.mean():.1f}, contrast={x.contrast_std.mean():.1f}, sharpness proxy={x.sharpness_edge_variance.mean():.1f}, modes={x['mode'].value_counts().to_dict()}, portrait={int((x.height>x.width).sum())}, landscape/square={int((x.width>=x.height).sum())}.")
quality += ['Brightness, contrast and edge-variance are pixel-level proxies and are not clinical image-quality scores. The sample grid supports review of presentation, orientation, labels and artifacts; automated measurements cannot reliably classify single-knee versus bilateral views or establish acquisition provenance.', 'Per-class shifts in file properties and image statistics may provide acquisition shortcuts; they are descriptive associations and should be reviewed visually and by source metadata.', 'No patient or examination identifiers are present in this class-folder structure; filenames were not treated as patient identifiers. Patient-level separation cannot be verified. Obtain a trusted patient/exam mapping and split by patient before evaluation.', 'Folder labels are not evidence of DXA-confirmed diagnoses. Verify label provenance, inclusion criteria, consent/licensing and source acquisition protocol before publication.']
(OUT/'image_quality_observations.txt').write_text('\n\n'.join(quality),encoding='utf-8')
summ=[{'metric':f'{c} valid images','value':int(counts[c])} for c in CLASSES]+[{'metric':f'{c} percentage','value':round(100*counts[c]/max(total,1),3)} for c in CLASSES]+[{'metric':'total files','value':nfiles},{'metric':'valid images','value':total},{'metric':'corrupted/undecodable supported files','value':len(bad)},{'metric':'unsupported extension files','value':int((~inv.supported).sum())},{'metric':'unique SHA-256 images','value':len(sha_groups)},{'metric':'extra exact duplicate files','value':exact_extra},{'metric':'cross-class exact duplicate groups','value':exact_cross},{'metric':'perceptual candidate pairs (<=5/64 bits)','value':phn}]
summ += [{'metric':f'Decoded format {k}','value':int(v)} for k,v in formats.items()]
summ += [{'metric':f'Filename extension {k}','value':int(v)} for k,v in ext_counts.items()]
for _,r in ds.iterrows():
 for stat in ['min','max','mean','median']: summ.append({'metric':f"{r['class']} {r['dimension']} {stat}",'value':r[stat]})
pd.DataFrame(summ).to_csv(OUT/'dataset_summary.csv',index=False)
S=getSampleStyleSheet(); S.add(ParagraphStyle(name='Smallx',parent=S['BodyText'],fontSize=8,leading=10))
story=[Paragraph('Knee Osteoporosis X-ray Dataset Analysis',S['Title']),Paragraph('Exploratory dataset assessment before model training',S['Heading2']),Paragraph(f"Local dataset: {DATA}<br/>Source: <link href='https://www.kaggle.com/datasets/mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset'>Kaggle dataset page</link><br/>Analysis date: 2026-12-08",S['BodyText']),Spacer(1,10),Paragraph('1. Structure and class distribution',S['Heading1']),Paragraph(f'All expected class folders were accessible. Scanned {nfiles} files; {total} valid readable images, {len(bad)} corrupted/undecodable supported files, and {int((~inv.supported).sum())} unsupported file extensions.',S['BodyText'])]
t=Table([['Class','Valid images','Percent']]+[[c,int(counts[c]),f'{counts[c]/max(total,1):.1%}'] for c in CLASSES]+[['Total',total,'100%']],colWidths=[2.4*inch,1.4*inch,1.3*inch]); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#193a56')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.4,colors.grey),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#edf3f7')]),('ALIGN',(1,1),(-1,-1),'CENTER')])); story += [t,Spacer(1,10),RImage(str(OUT/'class_distribution.png'),width=6.2*inch,height=3.8*inch),PageBreak(),Paragraph('2. Formats, dimensions and image quality',S['Heading1']),Paragraph('Decoded formats: '+fmt_text+'.',S['BodyText'])]
for _,r in ds.iterrows(): story.append(Paragraph(f"{r['class']} {r['dimension']}: min {r['min']}, max {r['max']}, mean {r['mean']:.1f}, median {r['median']:.1f} px (n={int(r['n'])}).",S['BodyText']))
story += [Spacer(1,8),RImage(str(OUT/'image_dimension_analysis.png'),width=6.4*inch,height=2.5*inch),Spacer(1,6),RImage(str(OUT/'image_quality_analysis.png'),width=6.4*inch,height=2.1*inch),PageBreak(),Paragraph('3. Integrity, leakage and limitations',S['Heading1']),Paragraph(f'Corrupted files: {len(bad)}. SHA-256 unique images: {len(sha_groups)}; additional exact duplicate copies: {exact_extra}; exact duplicate groups crossing labels: {exact_cross}. Perceptual candidate pairs (Hamming distance <=5/64): {phn}. Candidates require manual review.',S['BodyText'])]
for q in quality: story += [Paragraph(q,S['BodyText']),Spacer(1,5)]
story += [PageBreak(),Paragraph('4. Stratified sample images',S['Heading1']),Paragraph('Up to 10 deterministic random images per class. Each thumbnail retains its original aspect ratio; labels include filename and dimensions.',S['BodyText']),Spacer(1,8),RImage(str(OUT/'sample_images.png'),width=7.1*inch,height=3.8*inch),Paragraph('5. Preprocessing and ResNet-50 readiness',S['Heading1']),Paragraph('The files can proceed to controlled preprocessing after label provenance and patient/examination linkage are checked. Preserve originals, retain a manifest, review duplicate candidates and acquisition markers, then use a consistent documented resizing and intensity pipeline. Split by patient where a trusted mapping is available; without one, leakage risk remains. Fit normalization and augmentation decisions using training data only. Document RGB conversion, class imbalance handling, calibration and uncertainty evaluation. The local folder structure supplies no patient identifiers, clinical covariates, or verified DXA diagnosis evidence.',S['BodyText']),Spacer(1,8),Paragraph('Measurements are descriptive; pixel statistics do not establish clinical validity, diagnostic accuracy, or patient independence.',S['Smallx'])]
def foot(can,doc): can.saveState(); can.setFont('Helvetica',8); can.setFillColor(colors.grey); can.drawString(.6*inch,.35*inch,'Dataset EDA | 2026-12-08'); can.drawRightString(7.9*inch,.35*inch,f'Page {doc.page}'); can.restoreState()
SimpleDocTemplate(str(OUT/'dataset_analysis_report.pdf'),pagesize=letter,leftMargin=.6*inch,rightMargin=.6*inch,topMargin=.55*inch,bottomMargin=.6*inch,title='Knee Osteoporosis X-ray Dataset Analysis').build(story,onFirstPage=foot,onLaterPages=foot)
print(json.dumps({'total_files':nfiles,'valid_images':total,'classes':{c:int(counts[c]) for c in CLASSES},'formats':{str(k):int(v) for k,v in formats.items()},'corrupted':len(bad),'unsupported':int((~inv.supported).sum()),'exact_unique':len(sha_groups),'extra_exact_duplicates':exact_extra,'cross_class_exact_groups':exact_cross,'perceptual_candidate_pairs':phn,'results':str(OUT)},indent=2))
