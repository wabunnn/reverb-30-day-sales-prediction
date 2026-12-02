import argparse,json, pathlib,platform
import numpy as np,pandas as pd, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import *
p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('--out',default='results');a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.data);d['date']=pd.to_datetime(d.listing_published_date_utc); assert d.listing_id.is_unique
v=d.loc[(d.label_status=='determined') & d.followup_30_days_complete & ~d.sale_date_boundary_review & d.sold_within_30_days.notna()].copy().sort_values('date');v['y']=1-v.sold_within_30_days.astype(int)
b1=v.date.iloc[int(.7*len(v))];b2=v.date.iloc[int(.85*len(v))];gap=pd.Timedelta(days=30)
s={'train':v[v.date+gap<b1],'validation':v[(v.date>=b1)&(v.date+gap<b2)],'test':v[v.date>=b2]}
audit={'raw':len(d),'label_status':d.label_status.value_counts().to_dict(),'negative_duration':int((d.days_to_completed_order_calendar<0).sum()),'verified_price':int(d.price_at_publication_verified.sum()),'incomplete_followup_among_determined':int(((d.label_status=='determined')&~d.followup_30_days_complete).sum()),'boundary_among_mature_determined':int(((d.label_status=='determined')&d.followup_30_days_complete&d.sale_date_boundary_review).sum()),'eligible':len(v),'embargo_excluded':len(v)-sum(map(len,s.values())),'splits':{k:{'n':len(x),'unsold':int(x.y.sum()),'start':str(x.date.min().date()),'end':str(x.date.max().date())} for k,x in s.items()},'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}}
(out/'audit.json').write_text(json.dumps(audit,indent=2));print(audit)
def metrics(y,p,t):
 z=(p>=t).astype(int);tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();return dict(n=len(y),unsold=int(sum(y)),accuracy=accuracy_score(y,z),balanced_accuracy=balanced_accuracy_score(y,z),precision=precision_score(y,z,zero_division=0),recall=recall_score(y,z,zero_division=0),f1=f1_score(y,z,zero_division=0),roc_auc=roc_auc_score(y,p) if len(set(y))==2 else np.nan,average_precision=average_precision_score(y,p) if len(set(y))==2 else np.nan,brier=brier_score_loss(y,p),tn=tn,fp=fp,fn=fn,tp=tp)
rows=[];cats=[];cis=[];sweep=[];rng=np.random.default_rng(42)
for spec in ['reduced','export_price_sensitivity']:
 cat=['make','model','product_type','subcategory_1','condition'];num=[] if spec=='reduced' else ['exported_listing_price','exported_shipping_price'];cols=cat+num
 for name,model in [('majority',DummyClassifier(strategy='most_frequent')),('logistic',LogisticRegression(max_iter=2000,random_state=42)),('random_forest',RandomForestClassifier(n_estimators=300,min_samples_leaf=10,random_state=42,n_jobs=-1))]:
  pre=ColumnTransformer([('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat)]+([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num)] if num else []));pipe=make_pipeline(pre,model);pipe.fit(s['train'][cols],s['train'].y)
  probs={k:pipe.predict_proba(s[k][cols])[:,1] for k in ['validation','test']};yv=s['validation'].y.to_numpy();yt=s['test'].y.to_numpy();pv=probs['validation'];pt=probs['test'];grid=np.arange(.05,.96,.01)
  scores=[metrics(yv,pv,t) for t in grid];best=max(range(len(grid)),key=lambda i:(scores[i]['f1'],scores[i]['balanced_accuracy'],grid[i]));threshold=float(grid[best]);sweep.extend(dict(spec=spec,model=name,threshold=t,**m) for t,m in zip(grid,scores))
  for mode,t in [('default',.5),('validation_f1',threshold)]:
   if name=='majority' and mode!='default':continue
   for k,y,pr in [('validation',yv,pv),('test',yt,pt)]:rows.append(dict(spec=spec,model=name,mode=mode,split=k,threshold=t,**metrics(y,pr,t)))
   if spec=='reduced':
    # Resample publication-date clusters, retaining within-day dependence.
    groups=[np.flatnonzero(s['test'].date.to_numpy()==day) for day in s['test'].date.unique()];boot=[]
    for _ in range(500):
     ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);boot.append(metrics(yt[ix],pt[ix],t))
    for metric in ['recall','precision','f1','balanced_accuracy','roc_auc','average_precision']:
     lo,hi=np.nanpercentile([m[metric] for m in boot],[2.5,97.5]);cis.append(dict(model=name,mode=mode,metric=metric,lower=lo,upper=hi))
    if mode=='validation_f1':
     for c in s['test'].product_type.unique():
      mask=s['test'].product_type.eq(c).to_numpy();cats.append(dict(model=name,category=c,**metrics(yt[mask],pt[mask],t)))
for name,records in [('metrics',rows),('threshold_validation',sweep),('category_metrics',cats),('confidence_intervals',cis)]:pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
