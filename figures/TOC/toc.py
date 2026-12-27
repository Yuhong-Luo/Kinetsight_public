import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LC
from scipy.interpolate import interp1d
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42})
pt=lambda s:np.array([[int(v)/1000 for v in p.split(',')] for p in s.split()])
H=pt("-410,1265 -263,1088 -115,912 32,735 180,558 328,381 475,205 26,730 471,201 -417,1260 -270,1083 -130,900 7,714 162,542 318,374 459,192 -430,1249 -285,1071 -160,877 -41,678 128,513 302,359 431,169 -465,1222 -331,1039 -236,825 -148,606 65,453 267,325 379,128 -574,1151 -474,960 -408,731 -311,498 -13,396 207,271 337,76 -807,1068 -742,831 -612,625 -371,424 -61,450 157,237 378,64 -915,1081 -887,763 -692,563 -341,463 -73,490 151,249 402,82 -838,1131 -886,778 -673,554 -353,504 -69,465 165,273 381,83 -812,1148 -886,788 -360,510 -66,460 172,286 375,87 -687,573 -65,464 176,292 375,91 -887,815 -735,607 -372,494 183,307 -801,1173 -913,864 -837,655 -407,506 -70,474 197,339 367,113 -786,1213 -985,971 -875,671 -517,530 -112,472 206,387 354,134 -749,1246 -838,1095 -783,640 -589,511 -199,483 175,416 340,152 -725,1261 -837,1016 -805,640 -536,513 154,415 331,147 -729,1255 -948,899 -834,628 -477,521 -188,480 121,423 314,142 -946,912 -831,628 -769,1220 -931,944 -506,513 -182,480 132,425 -776,1212 -920,953 -822,626 -512,513 -774,1213 -915,950 -908,941 -914,922 138,420 -926,914 -926,919 -922,930")
S=pt("-115,912 -664,666 96,379 -902,939 -195,471 -777,1222 -839,620 -822,624")
def V(x,y): return sum(A*np.exp(a*(x-p)**2+b*(x-p)*(y-q)+c*(y-q)**2) for A,a,b,c,p,q in ((-200,-1,0,-10,1,0),(-100,-1,0,-10,0,.5),(-170,-6.5,11,-6.5,-.5,1.5),(15,.7,.6,.7,-1,1)))
def g(P,h=1e-5): x,y=P.T; return np.c_[(V(x+h,y)-V(x-h,y))/2/h,(V(x,y+h)-V(x,y-h))/2/h]
A,B=np.array([-.558,1.442]),np.array([.623,.028]); u=np.linspace(0,1,61); Q=A+(B-A)*u[:,None]
for _ in range(12000):
    Q[1:-1]-=2e-4*g(Q)[1:-1]; d=np.r_[0,np.cumsum(np.hypot(*np.diff(Q,axis=0).T))]; Q=interp1d(d/d[-1],Q,axis=0)(u)
K,R,N='#1A1A1A','#C00000','#DCE6EF'
f=plt.figure(figsize=(3.25,1.75)); a=f.add_axes([0,0,1,1]); a.set(xlim=(0,234),ylim=(126,0)); a.axis('off')
def L(x,y,c=K,w=.5,**k): a.plot(x,y,c=c,lw=w,**{'solid_capstyle':'butt','zorder':3,**k})
def T(x,y,s,c=K,z=6.5,ha='left',**k): a.text(x,y,s,color=c,fontsize=z,ha=ha,va='baseline',zorder=9,**k)
def X(x,y,r=1.6,w=.75): L([x-r,x+r],[y-r,y+r],K,w,zorder=6); L([x-r,x+r],[y+r,y-r],K,w,zorder=6)
def O(x,y,r,c,w): a.add_patch(plt.Circle((x,y),r,fc='w',ec=c,lw=w,zorder=5))
def box(x,y,w,h,fc='none',ec=K,z=4): a.add_patch(plt.Rectangle((x,y),w,h,fc=fc,ec=ec,lw=.5 if ec!='none' else 0,zorder=z))
def ar(p,q,s='->',w=.5): a.annotate('',q,p,arrowprops=dict(arrowstyle=s+',head_length=.2,head_width=.11',lw=w,color=K,shrinkA=0,shrinkB=0),zorder=6)
x0,x1,y0,y1=-1.32,1.08,-.45,2.; lv=np.linspace(-146,60,12)
cm=LC.from_list('m',['#7FB2D6','#A9D0D3','#D3E6C8','#F5F1CB','#F6DDB0','#EDBB93','#DD9180'])
GX,GY=np.meshgrid(np.linspace(x0,x1,600),np.linspace(y0,y1,500)); Z=np.minimum(V(GX,GY),60); ts=Q[V(*Q.T)[:35].argmax()]
for ox,name in ((5,'CI-NEB'),(77,'KinetSight')):
    px=lambda x:ox+(x-x0)/(x1-x0)*68; py=lambda y:5+(y1-y)/(y1-y0)*70
    a.contourf(px(GX),py(GY),Z,levels=lv,cmap=cm,extend='both',zorder=1); a.contour(px(GX),py(GY),Z,levels=lv[:-1],colors='#6b6b6b',linewidths=.2,linestyles='solid',zorder=2); box(ox,5,68,70)
    if ox==5: a.scatter(px(H[:,0]),py(H[:,1]),marker='x',s=2.4,lw=.4,c=K,zorder=2.5)
    L(px(Q[:,0]),py(Q[:,1]),R,1.1); O(px(A[0]),py(A[1]),1.8,K,.5); O(px(B[0]),py(B[1]),1.8,K,.5); O(px(ts[0]),py(ts[1]),1.8,R,.9)
    if ox==77: [X(px(p),py(q),1.6,.9) for p,q in S]
    T(px(A[0]),py(A[1])-3.7,'IS',ha='center'); T(px(B[0])+2,py(B[1])+9.3,'FS',ha='center'); T(px(ts[0])-9,py(ts[1])+6.8,'TS',ha='center'); T(ox+66.5,15,name,z=7,ha='right')
X(41,81.5); T(45,83.8,'DFT calculation'); L([98,106],[81.5]*2,R,1); T(108.5,83.8,'NEB path')
s=np.linspace(0,1,161); G=lambda c,w:np.exp(-((s-c)/w)**2); st=1/(1+np.exp(-(s-.37)/.06)); e=G(.27,.13)+.27*st; m=.33*G(.3,.1495)+.05*st; e-=e[0]; m-=m[0]
x=163+64*s; Y=lambda v:68-47*v/e.max(); a.fill_between(x,Y(e),Y(m),color=N,lw=0,zorder=1); L(x,Y(m),'#6A6A6A',.8,ls=(0,(4,3))); L(x,Y(e),R,1); box(161,5,68,70)
k=e.argmax(); xk=x[k]; [X(x[i],Y(e[i])) for i in (20,66,122)]; ar((xk,Y(m[k])-.5),(xk,Y(e[k])+2.2),'<->'); O(xk,Y(e[k]),1.9,R,.9)
T(xk-12,Y(e[k])-4,'next DFT (BO)'); ym=Y(.66); L([xk+.6,xk+10],[ym,ym],w=.4); T(xk+11.3,ym+2.2,'GP residual'); T(182.8,70.8,'MLIP','#5A5A5A',ha='center')
T(195,83.8,'Reaction coordinate',ha='center'); a.text(155.5,40,'Energy',rotation=90,fontsize=6.5,color=K,ha='center',va='center')
box(5,113,140,9.5,N); T(75,120,'charge-density cache',ha='center'); T(27.5,95.9,'SCF steps','#4F7FA6')
for i,(b,n) in enumerate(((6,14),(80,10),(124,10))):
    [box(b+2.15*j,98.5,1.35,9.5,'#4F7FA6','none') for j in range(n)]; T(b-.5,95.9,f'DFT {i+1}')
    if i: ar((b-3.4,113),(b-3.4,101.5),w=.6); T(b-6.8,107.3,'read',ha='right')
    else: q=b+2.15*(n-1)+4.55; ar((q,101.5),(q,112.6),w=.6); T(q+3.2,107.3,'write')
T(193,104.6,'26–108× fewer DFT',z=8.5,ha='center'); T(193,115.6,'calls than CI-NEB',z=8.5,ha='center')
f.savefig('toc.png',dpi=600); f.savefig('toc.pdf')
from PIL import Image
Image.open('toc.png').convert('RGB').save('toc.tif',dpi=(600,600),compression='tiff_lzw')
