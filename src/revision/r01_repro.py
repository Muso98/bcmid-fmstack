import sys, time, pickle; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
T=time.time()
c,f,e=tok(WORK + '/tok/tok_fm_mg.npz'); XMG=pool(c,e)
c,f,e=tok(WORK + '/tok/tok_fm_us.npz'); XUS=pool(c,e)
m=np.ones(len(Y),bool)
fm=base_folds(XMG,m,Y); print('mg',time.time()-T,flush=True)
fu=base_folds(XUS,m,Y); print('us',time.time()-T,flush=True)
P,_=stack([fm,fu],Y); print('stack',macro(Y,P))
Pm,_=oof(fm,len(Y)); Pu,_=oof(fu,len(Y)); print('mg',macro(Y,Pm),'us',macro(Y,Pu))
pickle.dump(dict(mg=fm,us=fu),open(WORK + '/rev_full.pkl','wb'))
B={n:pickle.load(open(f'{WORK}/cache5/{n}.pkl','rb')) for n in ['mc','sig']}
print('cached mg',macro(Y,B['mc']['P']),'us',macro(Y,B['sig']['P']))
print('maxdiff', np.abs(Pm-B['mc']['P']).max())
