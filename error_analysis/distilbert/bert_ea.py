"""DistilBERT error analysis (typo p=0.10, draw 0), same rules as the baseline analysis.
Run from the repository root:  python error_analysis/distilbert/bert_ea.py --data-dir data
Writes bert_errors_seed{0,1,2}.csv and bert_error_summary.csv next to this script."""
import sys, os, re, argparse, numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,ROOT)
import run_all as R
ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',default=os.path.join(ROOT,'data')); A,_=ap.parse_known_args()
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
Xtr,ytr,Xva,yva,Xte,yte,names=R.load_data(A.data_dir)
Xty=[R.yazim_hatasi_ekle(t,oran=0.10,seed=i)[0] for i,t in enumerate(Xte)]
tf=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2,sublinear_tf=True)
clf=OneVsRestClassifier(LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42),n_jobs=1).fit(tf.fit_transform(Xtr),ytr)
feats=tf.get_feature_names_out(); single=np.array([' ' not in f for f in feats])
kw={n:set(feats[np.argsort(np.where(single,clf.estimators_[j].coef_[0],-np.inf))[::-1][:30]]) for j,n in enumerate(names)}
b=np.load(os.path.join(ROOT,'outputs','baseline_demo.npz'),allow_pickle=True)
tok=r"\[[^\[\]\n]*\]|[A-Za-z]+|[^A-Za-z\[\]]+|[\[\]]"
labs=lambda r:[names[j] for j in range(len(r)) if r[j]==1]
def analyse(pc,pt,tag):
    right=(pc==yte).all(1); idx=np.where(right&(pt!=yte).any(1))[0]; rows=[]
    for i in idx:
        g,p=labs(yte[i]),labs(pt[i]); ch=[(x,y) for x,y in zip(re.findall(tok,Xte[i]),re.findall(tok,Xty[i])) if x!=y]
        lost=[e for e in g if e not in p]; gained=[e for e in p if e not in g]
        if not p: c='1. Empty prediction'
        elif set(p)=={'neutral'} and set(g)-{'neutral'}: c='2. Shift to neutral'
        elif not lost: c='3. Spurious extra label'
        elif not gained and len(g)>=2: c='4. Partial loss (multi-label)'
        else: c='5. Shift to a wrong emotion'
        el=any(e!='neutral' for e in lost); k=any(x.lower() in kw[e] for e in lost for x,_ in ch)
        rows.append(dict(idx=int(i),text_clean=Xte[i],text_typo=Xty[i],changed_words=', '.join(f'{x}→{y}' for x,y in ch),gold=', '.join(g),pred_typo=', '.join(p) or '(empty)',lost=', '.join(lost),gained=', '.join(gained),category=c,emotion_lost=el,keyword_typo_emotion=el and k))
    d=pd.DataFrame(rows); back=int(((pt==yte).all(1)&~right).sum())
    return d,int(right.sum()),back
base,bn,bb=analyse(b['clean'],b['typo'],'base')
out=[]; sums={}
for s in [0,1,2]:
    z=np.load(os.path.join(ROOT,'reference',f'preds_seed{s}.npz')); d,n,back=analyse(z['clean'],z['(0.1, 0)'],s)
    d.to_csv(os.path.join(HERE,f'bert_errors_seed{s}.csv'),index=False); sums[s]=d
    out.append(dict(seed=s,exact_clean=n,became_wrong=len(d),pct=round(100*len(d)/n,1),back=back,emotion_lost=int(d.emotion_lost.sum()),keyword=int(d.keyword_typo_emotion.sum()),**d.category.value_counts().sort_index().to_dict()))
out.append(dict(seed='baseline',exact_clean=bn,became_wrong=len(base),pct=round(100*len(base)/bn,1),back=bb,emotion_lost=int(base.emotion_lost.sum()),keyword=int(base.keyword_typo_emotion.sum()),**base.category.value_counts().sort_index().to_dict()))
T=pd.DataFrame(out); T.to_csv(os.path.join(HERE,'bert_error_summary.csv'),index=False); print(T.T.to_string())
d1=sums[1]; print('\nseed1 overlap with baseline errors:',len(set(d1.idx)&set(base.idx)),'of',len(d1))
# per category share seed1 vs baseline
for nm,d in [('bert1',d1),('base',base)]:
    print(nm,(100*d.category.value_counts(normalize=True)).round(1).sort_index().to_dict())
# typo->known word among BERT errors? skip. show seed1 short examples per category
for c,g in d1.groupby('category'):
    g=g.assign(L=g.text_clean.str.len()).sort_values('L')
    g=g[~g.text_clean.str.contains('fuck|cunt|rap',case=False)]
    print('\n',c); print(g[['idx','text_clean','changed_words','gold','pred_typo']].head(3).to_string(index=False))
