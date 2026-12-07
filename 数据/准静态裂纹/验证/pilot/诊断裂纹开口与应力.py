# -*- coding: utf-8 -*-
import json,math,sys
import numpy as np
from odbAccess import openOdb
from abaqusConstants import INTEGRATION_POINT
odb_path,out_path=sys.argv[1:3]
o=openOdb(odb_path,readOnly=True)
inst=o.rootAssembly.instances['GEAR_95-1']
node_map={n.label:n for n in inst.nodes}
element_map={e.label:e for e in inst.elements}
frame=o.steps['Load'].frames[-1]
s=frame.fieldOutputs['S']
uv={}
if 'U' in frame.fieldOutputs:
 us=frame.fieldOutputs['U'].getSubset(region=inst); uv={v.nodeLabel:np.array(v.data) for v in us.values}
# phase0 geometry in global assembly coordinates
a0=math.pi; th=math.radians(1.5157894736842108); rf=69.375
angle=a0+th; start=np.array([93+rf*math.cos(angle),rf*math.sin(angle)])
axis=np.array([math.cos(math.pi/4),math.sin(math.pi/4)]); normal=np.array([-axis[1],axis[0]])
points=[start+normal*0.1,start-normal*0.1]
mouth=[]
for pt in points:
 label=min(inst.nodes,key=lambda n:(np.array(n.coordinates[:2])-pt)@ (np.array(n.coordinates[:2])-pt)).label
 mouth.append({'label':label,'point':node_map[label].coordinates.tolist(),'u':[float(x) for x in uv.get(label,[0,0,0])]})
gap=float((np.array(mouth[0]['u'])-np.array(mouth[1]['u']))@normal) if uv else None
ss=s.getSubset(region=inst,position=INTEGRATION_POINT)
near=[]
for v in ss.values:
 el=element_map[v.elementLabel]
 c=np.mean([np.array(node_map[n].coordinates) for n in el.connectivity],axis=0)
 d=min(np.linalg.norm(c[:2]-pt) for pt in points)
 if d<0.8:
  near.append((d,v.elementLabel,c,v.data))
near.sort(key=lambda x:x[0])
stress=[]
for d,label,c,data in near[:12]:
 # CPS4R components S11,S22,S33,S12
 s11,s22,s33,s12=data[:4]
 pr=0.5*(s11+s22)+math.sqrt((0.5*(s11-s22))**2+s12**2)
 stress.append({'element':label,'centroid':c.tolist(),'distance_mm':float(d),'S11':float(s11),'S22':float(s22),'S12':float(s12),'max_principal':float(pr)})
res={'odb':odb_path,'mouth_points':mouth,'mouth_opening_projection_mm':gap,'near_mouth_stress':stress}
with open(out_path,'w',encoding='utf-8') as f: json.dump(res,f,ensure_ascii=False,indent=2)
print(json.dumps(res,ensure_ascii=False))
o.close()
