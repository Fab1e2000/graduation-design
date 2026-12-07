import sys,numpy as np
from odbAccess import openOdb
from abaqusConstants import INTEGRATION_POINT
p,out=sys.argv[1:3]
o=openOdb(p,readOnly=True); inst=o.rootAssembly.instances['GEAR_95-1']; nm={n.label:n for n in inst.nodes}; em={e.label:e for e in inst.elements}
f=o.steps['Load'].frames[-1]; us=f.fieldOutputs['U'].getSubset(region=inst); uv={v.nodeLabel:np.array(v.data) for v in us.values}; ss=f.fieldOutputs['S'].getSubset(region=inst,position=INTEGRATION_POINT)
rows=[]
for v in ss.values:
 el=em[v.elementLabel]; coords=np.array([nm[n].coordinates[:2] for n in el.connectivity]); c=coords.mean(axis=0); u=np.mean([uv[n][:2] for n in el.connectivity],axis=0); a,b,_,sh=v.data; vm=np.sqrt(0.5*((a-b)**2+(b-float(v.data[2]))**2+(float(v.data[2])-a)**2)+3*sh*sh)
 rows.append([c[0],c[1],c[0]+u[0],c[1]+u[1],vm])
np.savez_compressed(out,data=np.array(rows),columns=np.array(['x','y','x_deformed','y_deformed','mises_MPa']))
print('EXPORTED',len(rows),out);o.close()
