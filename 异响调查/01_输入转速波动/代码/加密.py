from 试验 import *
base=pd.read_csv(DATA/'基础工况.csv')
# Densify both state changes and last persistent-impact boundary.
grid=[]
for a,d in base.groupby('A_pct'):
    if not a:continue
    for left,right in zip(d.itertuples(),list(d.itertuples())[1:]):
        if left.state!=right.state:
            grid.extend(dict(a=a,t=t) for t in np.linspace(left.T_Nm,right.T_Nm,11)[1:-1])
fine=batch(grid,'局部加密')
total=pd.concat([fine,base]).sort_values('T_Nm')
rows=[]
for a,d in total.groupby('A_pct'):
    if not a:continue
    lo=d[d.state>=3].T_Nm.max()
    hi=d[d.T_Nm>lo].T_Nm.min()
    rows.append([a,lo,hi])
pd.DataFrame(rows,columns=['A_pct','last_hit','next_quiet']).to_csv(DATA/'临界区间.csv',index=False)
batch([dict(a=a,t=t,sub=32,warm=4,mult=2) for a,l,h in rows for t in (l,h)]+[dict(a=.2,t=0,sub=32,warm=4,mult=2)],'临界复核')
