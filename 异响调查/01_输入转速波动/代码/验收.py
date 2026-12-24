"""Read-only checks for generated results. Run after 输出.py."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.io import wavfile
root=Path(__file__).resolve().parents[1]
path=root/'数据'
read=lambda name:pd.read_csv(path/(name+'.csv'))
d=read('基础工况')
assert len(d)==162 and not d.duplicated(['A_pct','T_Nm']).any()
assert np.isfinite(d.to_numpy()).all()
html=(root/'敲击实验.html').read_text()
payload=json.loads(html.split('const {records,names,pal}=')[1].split(', $=id=>')[0])
assert len(payload['records'])==162
peak=mute=0
for r,item in zip(d.itertuples(),payload['records']):
    k=f'A{r.A_pct:g}_T{r.T_Nm:g}'
    assert k==item['id'] and item['st']==r.state
    with np.load(path/(k+'.npz')) as rec:
        n=len(rec['acc'])
        assert n==104828 and all(np.isfinite(rec[col]).all() for col in rec)
        assert all(rec[col].shape==(n,) for col in ('F','v','z'))
        assert (np.diff(rec['time'])>0).all()
        assert (rec['speed']>=1e-4).sum()==r.events
        assert abs(np.std(rec['acc'])-r.rms)<.005
    for sound in ['轴心','共振']:
        fs,y=wavfile.read(root/'音频'/(k+'_'+sound+'.wav'))
        assert fs==12800 and y.shape==(n,) and y.dtype==np.int32
        peak=max(peak,abs(y.astype(int)).max())
        mute+=int(not y.any())
assert peak<2147483647 and mute==2
print('162 cases / 324 WAV; max PCM',peak,'silent',mute)
base=d.set_index(['A_pct','T_Nm'])
print('State counts',d.state.value_counts().to_dict())
for r in read('步长与预热').itertuples():
    ref=base.loc[r.A_pct,r.T_Nm]
    assert ref.state==r.state
    if r.sub==64: print(r.A_pct,r.T_Nm,'RMS change %',round((r.rms/ref.rms-1)*100,4))
checks=read('临界复核').set_index(['A_pct','T_Nm'])
for a,l,h in read('临界区间').values:
    assert checks.loc[a,l].state>=3 and checks.loc[a,h].state<3
assert len(list((root/'图形').glob('*.png')))==5
print('Eight transition brackets confirmed')
