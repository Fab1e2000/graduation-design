from 试验 import *
import wave
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.font_manager import fontManager
df=pd.read_csv(DATA/'基础工况.csv')
bound=pd.read_csv(DATA/'临界区间.csv')
audio=BASE/'音频'
figs=BASE/'图形'
for path in (audio,figs):path.mkdir(exist_ok=True)
ink='#142e42'; teal='#087e79'; rust='#cd4d2c'; gold='#e1a040'
pal=['#dae2e6','#b6e4d9','#f9d18a','#d95332','#613c78']
names=['无力接触边界','稳定接触','弱或间歇接触','单侧敲击','双侧敲击']
plt.rcParams.update({'font.family':['PingFang HK','Heiti TC','DejaVu Sans'],'font.size':11,'axes.titlelocation':'left',
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#adc0cc','axes.labelcolor':ink,'text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.unicode_minus':False,'axes.grid':True,'grid.alpha':.19,'axes.axisbelow':True})
def fig(n,m,title,size=(11,6)):
    f,axs=plt.subplots(n,m,figsize=size,layout='constrained')
    f.suptitle(title,x=.012,ha='left',fontsize=17,fontweight='bold')
    return f,axs
def save(f,tag,note):
    f.supxlabel(note,fontsize=10,color='#486278')
    f.savefig(figs/(tag+'.png'),dpi=170)
    plt.close(f)
def data(a,t):
    with np.load(DATA/(key(a,t)+'.npz')) as d:return dict(d)
def clips(x):
    # Modal illustration from the same acceleration, no added impacts.
    x=signal.sosfiltfilt(signal.butter(2,20,fs=FS,btype='high',output='sos'),x)
    struct=sum(signal.lfilter(*signal.iirpeak(f,12,fs=FS),x) for f in [825,1724,4724])
    fade=np.ones(len(x));fade[:128]=np.linspace(0,1,128);fade[-128:]=fade[:128][::-1]
    return np.array([x,struct])*fade
def media():
    peak=0
    records=[]
    for r in df.itertuples():
        a,t=r.A_pct,r.T_Nm
        d=data(a,t)
        peak=max(peak,np.max(np.abs(clips(d['acc']))))
        st=0 if not a and not t else r.state
        # One-sixth second, two modulation cycles; preserve minima/maxima per pixel.
        z=d['z'][:2132]*1e6
        force=d['F'][:2132].reshape(-1,4)
        records.append(dict(a=a,t=t,id=key(a,t),st=st,pct=r.free_pct,peak=r.peak_N,n=r.events,
          b=r.back_events,rms=r.rms,energy=r.energy_uJ,env=r.env12,velocity=r.max_mm_s,
          z=z[::4].astype(float).round(5).tolist(),f=force[np.arange(len(force)),np.argmax(abs(force),axis=1)].astype(float).round(5).tolist()))
    gain=.89/peak
    print('Common gain',gain)
    for rec in records:
        x=data(rec['a'],rec['t'])['acc']
        for label,y in zip(['轴心','共振'],clips(x)):
            pcm=np.rint(8388607*gain*y).astype('<i4').view('u1').reshape(-1,4)[:,:3]
            with wave.open(str(audio/(rec['id']+'_'+label+'.wav')),'wb') as w:
                w.setparams((1,3,FS,0,'NONE','not compressed'))
                w.writeframes(pcm.tobytes())
    payload=json.dumps(dict(records=records,names=names,pal=pal,gain=gain),ensure_ascii=False,separators=(',',':'))
    (BASE/'敲击实验.html').write_text((HERE/'界面.html').read_text().replace('__DATA__',payload))
def plots():
    f,ax=fig(1,1,'01    敲击集中在极轻载区    /    162 组健康轮试验',(12,5.6))
    states=df.state.to_numpy().reshape(len(A),len(T)).copy();states[0,0]=0
    ax.grid(False);ax.imshow(states,cmap=ListedColormap(pal),vmin=-.5,vmax=4.5,origin='lower',aspect='auto')
    ax.set(xticks=range(len(T)),xticklabels=[f'{t:g}' for t in T],yticks=range(len(A)),yticklabels=[f'{a:g}%' for a in A],ylabel='转速波动幅度',xlabel='第一级从动轮负载（N·m，按采样点等距排列）')
    for j in range(len(A)):
        for i,k in enumerate(states[j]):ax.text(i,j,['–','I','II','III','IV'][k],ha='center',va='center',color='white' if k>2 else ink)
    ax.legend(handles=[Patch(color=p,label=n) for p,n in zip(pal,names)],ncol=5,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    save(f,'01_状态矩阵','零波动、零载时没有接触力。持续敲击要求至少一半完整激励周期中出现达到速度门槛的再接触。')
    ts=[.005,.01,.02];colors=['#613c78',rust,teal]
    f,axs=fig(3,1,'02    加载后的啮合力与齿面分离    /    波动 1%',(11,7))
    raw=[]
    for ax,t,col in zip(axs,ts,colors):
        full=run(1,t)[:51200].copy();raw.append(full)
        F,z=full.T[:2];time=np.arange(len(z))/204.8
        ax.fill_between(time,0,1,where=(z<0)&(z>-60e-6),color='#fae8ca',transform=ax.get_xaxis_transform())
        ax.plot(time,F,color=col,lw=.8);ax.set(xlim=(0,250),ylabel='法向力 / N',title=f'{t:g} N·m   ·   '+names[df.query('A_pct==1 and T_Nm==@t').state.iloc[0]])
    axs[-1].set_xlabel('时间 / ms')
    save(f,'02_力与分离','浅橙底色表示处于齿隙内，负力代表齿背接触。为显示稳定工况的小幅变化，各行纵轴独立。')
    f,axs=fig(2,1,'03    看清一次齿背碰撞    /    1% 波动，0.005 N·m')
    F,z,v=raw[0].T[:3];time=np.arange(len(z))/204.8
    idx=np.argmin(F[:17066]);mark=time[idx]
    axs[0].plot(time,z*1e6,color=ink);axs[0].axhspan(-60,0,color='#fae8ca',alpha=.55)
    axs[0].axvline(mark,color=rust,ls='--')
    axs[0].set(xlim=(0,166.67),ylim=(-68,8),yticks=[-60,-30,0],ylabel='相对位移 / μm',xlabel='时间 / ms')
    axs[1].plot((time-mark)*1000,z*1e6+60,color=teal,marker='.',ms=4)
    axs[1].axhline(0,color=ink,lw=.7)
    axs[1].set(xlim=(-400,800),xlabel='距齿背力峰值的时间 / μs',ylabel='与齿背的距离 / μm')
    sel=(time-mark>-.41)&(time-mark<.81)
    axs[1].set_ylim((z[sel]*1e6+60).min()-.05,(z[sel]*1e6+60).max()+.05)
    save(f,'03_齿隙运动','上图 0 μm 为工作面，−60 μm 为齿背。下图负值为模型中的齿背弹性压缩，点为积分样本。')
    f,ax=fig(1,1,'04    持续敲击消失的负载区间    /    理想健康齿形',(10,5.4))
    lo=bound.last_hit;hi=bound.next_quiet
    ax.loglog(bound.A_pct,(lo+hi)/2,color=teal,lw=1.2,ls='--')
    ax.errorbar(bound.A_pct,(lo+hi)/2,yerr=(hi-lo)/2,fmt='o',capsize=6,color=ink,ms=4)
    for a,l,h in bound.values:ax.annotate(f'{l:g}–{h:g}',(a,h),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
    ax.set(xticks=A[1:],xticklabels=[f'{a:g}%' for a in A[1:]],xlim=(.055,16),ylim=(.0008,.3),xlabel='转速波动幅度',ylabel='RP2 负载 / N·m')
    ax.minorticks_off()
    save(f,'04_临界负载','上下端点分别为最后一个持续敲击点及其后的首个非持续点。虚线连接区间中点，仅辅助阅读。')
    f,axs=fig(3,1,'05    同一波动下的轴心加速度与包络    /    波动 1%',(11,8))
    for t,col in zip(ts,colors):
        x=data(1,t)['acc']
        axs[0].plot(np.arange(3200)/12.8,x[:3200],lw=.8,color=col,label=f'{t:g} N·m')
        band=signal.sosfiltfilt(signal.butter(4,[1500,5500],fs=FS,btype='bandpass',output='sos'),x)
        env=np.sqrt((band[:len(band)//64*64].reshape(-1,64)**2).mean(1))
        for ax,y,fs in zip(axs[1:],[x,env],[FS,200]):
            w=np.hanning(len(y));p=np.abs(np.fft.rfft(w*(y-y.mean())))*2/w.sum()
            ax.plot(np.fft.rfftfreq(len(y),1/fs),20*np.log10(p+1e-10),color=col,lw=.8,alpha=.85)
    axs[0].legend(ncol=3,frameon=False,loc='upper right')
    axs[0].set(xlabel='时间 / ms',ylabel='加速度 / (m/s²)',xlim=(0,250))
    axs[1].set(xlabel='加速度频谱 / Hz',ylabel='幅值 / dB',xlim=(0,5500),ylim=(-115,10))
    axs[2].set(xlabel='高频 RMS 包络谱 / Hz',ylabel='幅值 / dB',xlim=(0,70),ylim=(-115,10))
    axs[2].axvline(12,ls='--',color=ink);axs[2].text(13,-5,'12 Hz')
    save(f,'05_加速度与频谱','幅值参考 1 m/s²，非声压级。高频带 1.5–5.5 kHz，每 5 ms 计算 RMS。12 Hz 为设定的驱动波动频率。')
if __name__=='__main__':
    plots()
    media()
