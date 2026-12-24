from pathlib import Path
import sys,ctypes as ct, subprocess,tempfile, json, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy import signal
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
DATA=BASE/'数据'
sys.path.insert(0,str(ROOT/'代码/集中参数模型'))
from 动力学模型 import Stage1LPM,Stage1Config
M=Stage1LPM(Stage1Config(input_freq_hz=2))
cfg=M.cfg
r1,r2=cfg.g1.base_radius,cfg.g2.base_radius
c,s=M.v1_full[:2]
mass=1/(1/M.me+1/cfg.g1.mass+1/cfg.g2.mass)
A=[0,.1,.2,.5,1,2,3,5,10]
T=[0,.001,.002,.005,.01,.02,.05,.1,.2,.3,.5,.75,1,2,3,5,7.5,10]
FS=12800
N=round(FS*5*95/58)
def calibrate():
    root=ROOT/'数据/准静态2D_正式/healthy'
    phases=pd.read_csv(next(root.glob('TVMS*11400点.csv'))).iloc[:120]
    rows=[]
    for name in phases.job_name:
        df=pd.read_csv(root/'原始曲线'/(name+'_曲线.csv'))
        df=df[df.reaction2_Nmm>1e-4]
        t=df.reaction2_Nmm.to_numpy()*1e-3
        x=df.theta1_rad.to_numpy()*r1
        k=np.polyfit(x[:3],t[:3]/r2,1)[0]
        rows.append([name,*t[:3],k,(t[1]-t[0])/(x[1]-x[0])/r2])
    frame=pd.DataFrame(rows,columns=['job','T1','T2','T3','k','k12'])
    assert len(set(frame.job))==120 and frame.k.min()>0
    return frame,np.concatenate([frame.k,M.stage1_tbl.egap_m[:120],M._fric_f,M._fric_m2])
cal,tab=calibrate()
tmp=tempfile.TemporaryDirectory()
lib=Path(tmp.name)/'rk.so'
subprocess.run(['cc','-O3','-shared','-fPIC',str(HERE/'solver.c'),'-o',str(lib),'-lm'],check=True)
solve=ct.CDLL(str(lib)).solve
solve.argtypes=[ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p]
solve.restype=None
def run(a,t,sub=16,warm=2,scale=1,gaps=0,mult=1):
    fs=FS*sub
    q=np.array([cfg.g1.mass,cfg.g2.mass,M.kb_diag[0],M.cb_diag[0],M.cb_diag[3],c,s,r1,r2,M.me,cfg.zeta_mesh,2*cfg.backlash_half,t,a/100,scale,gaps],float)
    out=np.empty((N*sub*mult,4),np.float32)
    solve(q.ctypes.data,tab.ctypes.data,fs,int(warm*fs),len(out),out.ctypes.data)
    assert np.isfinite(out).all()
    return out
# 0.1 mm/s: approximately 10 times the 0.1 Nm, constant-speed peak relative speed.
V0=1e-4
def key(a,t):return f'A{a:g}_T{t:g}'
def assess(a,t,sub=16,warm=2,scale=1,gaps=0,mult=1,save=False):
    raw=run(a,t,sub,warm,scale,gaps,mult)
    F,z,v,y=raw.T
    fs=FS*sub
    dur=len(F)/fs
    gap=2*cfg.backlash_half
    i=np.flatnonzero(((z[:-1]<=0)&(z[1:]>0))|((z[:-1]>=-gap)&(z[1:]< -gap)))
    side=np.where(z[i+1]>0,1,-1)
    frac=np.clip((np.where(side>0,0,-gap)-z[i])/(z[i+1]-z[i]),0,1)
    u=side*((1-frac)*v[i]+frac*v[i+1])
    time=(i+frac)/fs
    cycles=int(dur*12)
    def count(sign,threshold):
        mask=(side==sign)&(u>=threshold)&(time<cycles/12)
        return len(np.unique((12*time[mask]).astype(int)))
    # Count true backlash traversal, not force clipping during unloading.
    free=(z<0)&(z>-gap)
    def classify(threshold):
        front,back=count(1,threshold),count(-1,threshold)
        if min(front,back)>=cycles/2:return 4
        if max(front,back)>=cycles/2:return 3
        if not np.any(F) and not free.any():return 0
        if free.any() or not np.any(F):return 2
        return 1
    good=u>=V0
    energy=.5*mass*u[good]**2
    low=signal.resample_poly(y,1,sub,window=('kaiser',8.6),padtype='line')
    filt=signal.sosfiltfilt(signal.butter(4,[1500,5500],fs=FS,btype='bandpass',output='sos'),low)
    env=np.sqrt(np.mean(filt[:len(filt)//64*64].reshape(-1,64)**2,axis=1))
    w=np.hanning(len(env))
    amp=2*abs(np.sum(w*(env-env.mean())*np.exp(-2j*np.pi*12*np.arange(len(env))/200)))/w.sum()
    rms=lambda x:float(np.sqrt(np.mean(x.astype(float)**2)))
    thirds=np.array_split(low,3)
    if save:
        # Save filtered acceleration, instantaneous force, displacement and rate + full-rate crossing log.
        np.savez_compressed(DATA/(key(a,t)+'.npz'),acc=low,F=F[::sub],z=z[::sub],v=v[::sub],
          time=time,side=side.astype('i1'),speed=u,fs=FS)
    return dict(A_pct=a,T_Nm=t,sub=sub,warm_s=warm,k_scale=scale,profile=gaps,duration_s=dur,
      state=classify(V0),half=classify(V0/2),double=classify(V0*2),free_pct=100*free.mean(),no_force_pct=100*(F==0).mean(),
      front_cycles=count(1,V0),back_cycles=count(-1,V0),cycles=cycles,events=int(good.sum()),back_events=int((good&(side<0)).sum()),
      peak_N=np.max(abs(F)),max_mm_s=u.max(initial=0)*1000,energy_uJ=energy.sum()*1e6,
      power_uW=energy.sum()*1e6/dur,rms=rms(low),env12=amp,first=rms(thirds[0]),last=rms(thirds[-1]))
def batch(items,name):
    with ThreadPoolExecutor(6) as ex:
        rows=list(ex.map(lambda kw:assess(**kw),items))
    df=pd.DataFrame(rows)
    df.to_csv(DATA/(name+'.csv'),index=False,float_format='%.10g')
    return df
if __name__=='__main__':
    cal.to_csv(DATA/'刚度标定.csv',index=False)
    base=batch([dict(a=a,t=t,save=True) for a,t in itertools.product(A,T)],'基础工况')
    print(base.state.value_counts(),flush=True)
    checks=[dict(a=a,t=t,sub=k,warm=w,mult=m) for a,t in [(0,.1),(.1,0),(.1,.001),(1,.005),(1,.01),(1,.02),(5,.05),(10,.1),(10,10)] for k,w,m in [(32,2,1),(64,2,1),(16,4,2)]]
    batch(checks,'步长与预热')
    batch([dict(a=a,t=t,scale=k,gaps=g) for a,t in [(0,.001),(0,.1),(0,1),(.1,.001),(1,.01),(1,.02),(5,.05),(5,.1),(10,.1),(10,.2)] for k,g in [(.7,0),(1.3,0),(1,1)]],'刚度与轮廓')
