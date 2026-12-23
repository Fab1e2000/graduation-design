from pathlib import Path
out = Path(__file__).resolve().parent
s = (out / "点阵模板.html").read_text(encoding="utf-8")
old = '</label><button id="reset">'
new = '</label><label>显示 <select id="mode"><option value="all">所有采样点</option><option value="targets">自选目标载荷</option></select></label><label>目标 N·m <input id="loads" value="5, 10, 15, 20, 30" size="20"></label><button id="apply">应用</button><button id="reset">'
assert old in s
s = s.replace(old, new, 1)
s = s.replace('select,button{', 'input,select,button{', 1)
lines = s.splitlines()
for i, line in enumerate(lines):
    if line.startswith('<p class="note">'):
        lines[i] = '<p class="note">所有采样点来自各相位收敛原始加载曲线的实际反力矩；自选目标载荷在各曲线范围内按项目方法插值。刚度是统一健康接触参考角下的等效割线刚度；无效值及未达到目标的相位不显示。不同相位的载荷范围可能不同，低载区可能受接触起点影响。相位是原始局部采样范围，不是全周期插值。</p>'
    elif line.startswith('let points='):
        lines[i] = 'let points=[],xmin=0,xmax=1,ymin=0,ymax=1,zmax=1;'
    elif line.startswith('function setData()'):
        lines[i] = '''function targetPoints(){const loads=document.getElementById("loads").value.split(/[，,;；\\s]+/).map(Number).filter(v=>Number.isFinite(v)&&v>0);const out=[];for(const [phase,curve] of dataset.curves[select.value]){for(const t of new Set(loads)){if(!curve.length||t<curve[0][0]||t>curve[curve.length-1][0])continue;let l=0,r=curve.length;while(l<r){let m=(l+r)>>1;if(curve[m][0]<=t)l=m+1;else r=m}let j=l-1,th=curve[j][1];if(l<curve.length){let a=curve[j],b=curve[l];th=a[1]+(t-a[0])*(b[1]-a[1])/(b[0]-a[0])}let ste=th-dataset.reference_mrad/1000;if(ste>1e-12){let k=t/(ste*dataset.radius_mm**2);if(Number.isFinite(k)&&k>0)out.push([phase,t,k])}}}return out}
function setData(){points=document.getElementById("mode").value==="all"?dataset.cases[select.value]:targetPoints();tip.style.display="none";if(!points.length){ctx.clearRect(0,0,W,H);document.getElementById("meta").textContent="无可显示点：检查目标载荷或曲线范围";return}xmin=Math.min(...points.map(p=>p[0]));xmax=Math.max(...points.map(p=>p[0]));ymin=Math.min(...points.map(p=>p[1]));ymax=Math.max(...points.map(p=>p[1]));if(ymax===ymin){ymin=Math.max(0,ymin-1);ymax+=1}zmax=Math.ceil(Math.max(...points.map(p=>p[2]))*1.05/20)*20||20;document.getElementById("meta").textContent=`${points.length} 个点 · 参考角 ${dataset.reference_mrad.toFixed(4)} mrad`;draw()}'''
    elif line.startswith('for(const y of dataset.loads)'):
        lines[i] = 'for(let i=0;i<=4;i++){let y=ymin+(ymax-ymin)*i/4;line([xmin,y,0],[xmax,y,0],"#e4ebf2");label([xmin,y,0],y.toFixed(1),-10,4,"#536b82","right")}'
s = chr(10).join(lines)
s = s.replace('(p[1]-5)/25', '(p[1]-ymin)/(ymax-ymin||1)')
s = s.replace(',5,', ',ymin,').replace(',30,', ',ymax,').replace('[5,30]', '[ymin,ymax]')
s = s.replace('ctx.arc(item.q[0],item.q[1],2.7,', 'ctx.arc(item.q[0],item.q[1],points.length>10000?1.4:2.7,')
s = s.replace('载荷 ${best[1]} N·m', '载荷 ${best[1].toFixed(3)} N·m')
s = s.replace('select.addEventListener("change",setData);', 'select.addEventListener("change",setData);document.getElementById("apply").addEventListener("click",setData);document.getElementById("mode").addEventListener("change",setData);')
(out / "全载荷模板.html").write_text(s, encoding="utf-8")
