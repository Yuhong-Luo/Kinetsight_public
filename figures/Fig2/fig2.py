"""Figure 2 of the main text. Writes fig2.pdf (vector) and, if pdftoppm is available, fig2.png. Rows a and b: NiCu acquisition records. Row c: projected landscapes from landscape.py."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from PIL import Image
from plot_ch_diffusion_acquisition import make_panel as acquisition
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from io import BytesIO

W,H=920,731
OUT=Path(__file__).resolve().parent;parts=[]
plt.rcParams.update({'pdf.fonttype':42})
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':13})
page=plt.figure(figsize=(W/72,H/72))
def label(x,y,s,size=17,**kwargs):
    page.text(x/W,1-y/H,s,ha='center',va='center',fontsize=size,**kwargs)
def key(handles,y,x=.5,size=17):
    page.legend(handles=handles,loc='center',bbox_to_anchor=(x,y),bbox_transform=page.transFigure,
                fontsize=size,ncol=len(handles),frameon=False,handlelength=1.65,
                handletextpad=.5,columnspacing=1.25,borderpad=0)
key([Line2D([],[],color=c,ls=ls,lw=2,label=t) for c,ls,t in
     [('#222222','-','DFT reference'),('#e66101','--','ML baseline'),('#1f77b4','-','GP-corrected ML')]]
    +[Patch(facecolor='#9edae5',alpha=.5,label='Bayesian uncertainty')],1-15/H)
key([Line2D([],[],color=c,marker=m,ms=10,ls='',mec='#222222' if m=='s' else 'white',mew=1.1 if m=='s' else .8,label=t) for c,m,t in
    [('#1f77b4','o','NEB images (a, b)'),('#ffd166','s','Prior DFT, projected (a)'),('#d62728','D','Selected DFT sample (a)')]],1-40/H)
def embed(fig,left,w):
    fig.set_size_inches(w/72,403/72)
    fig.canvas.draw()
    for t in fig.findobj(plt.Text):
        if t.get_visible() and t.get_text() and t.get_window_extent().width>1:
            box=t.get_window_extent()
            assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,t.get_text()
    f=OUT/f'part_{left}.pdf';fig.savefig(f,transparent=True);parts.append((f,left,796-459))
    plt.close(fig)

a=acquisition('nicu9')
energy,ucb=a.axes
xlabel,xticks=ucb.get_xlabel(),ucb.get_xticks()
ucb.remove()                       # the acquisition scores are shown in panel b
energy.set_position([77/462,1-(45+305)/403,373/462,305/403])
energy.set_xticks(xticks)
energy.xaxis.set_major_formatter(FormatStrFormatter('%g'))
energy.tick_params(labelsize=18,labelbottom=True)
energy.set_xlabel(xlabel,fontsize=18.5,labelpad=8.5)
energy.yaxis.label.set_size(18.5)
for t in energy.texts:
    if t.get_text():t.set_fontsize(15.5)
energy.set_title(energy.get_title(loc='left').split('  ·')[0],loc='left',fontsize=16,pad=10)
energy.set_yticks([-.5,0,.5,1,1.5,2])
embed(a,0,462)
import csv
import numpy as np
from plot_ch_diffusion_acquisition import smooth_ucb
from scipy.interpolate import PchipInterpolator
rec=list(csv.DictReader(open(OUT/'nicu9_ucb_rounds.csv')))
b=plt.figure();HU,GAP,HS=70,7,50   # heights in pt: UCB score, gap, uncertainty
NAMES={9:'Highest uncertainty',10:'Highest UCB',14:'Repeated geometry',15:'Highest UCB'}
for j,(n,name) in enumerate(NAMES.items()):
    rr=[r for r in rec if int(r['round'])==n];x=np.array([float(r['coordinate']) for r in rr]);u=np.array([float(r['unc_eV']) for r in rr])
    sc=np.array([float(r['ucb_eV']) if r['ucb_eV'] else 0. for r in rr]);k=[int(r['dft_query']) for r in rr].index(1);m=[int(r['ucb_max']) for r in rr].index(1)
    left,top=(64+203*(j%2))/458,63+161*(j//2)
    ax=b.add_axes([left,1-(top+HU)/403,181/458,HU/403]);lo=b.add_axes([left,1-(top+HU+GAP+HS)/403,181/458,HS/403])
    smooth_ucb(ax,x,sc[1:-1],linewidth=1.5,markersize=6)
    ax.scatter(x[[0,-1]],[0,0],s=22,facecolors='white',edgecolors='#1f77b4',linewidth=1.2,zorder=3)
    ax.scatter(x[k],sc[k],s=165,facecolors='none',edgecolors='#c73535',lw=1.7,zorder=6)
    ax.scatter(x[m],sc[m],marker='*',s=95,color='#f5cb59',edgecolor='#383838',lw=.65,zorder=5)
    ax.annotate(f'img {k}',(x[k],sc[k]),xytext={9:(-12,14),10:(12,-5),14:(-12,13),15:(12,-5)}[n],textcoords='offset points',fontsize=15.5,color='#922626')
    ax.set_title(f'Round {n} · {name}',loc='left',fontsize=15.5,pad=5)
    ax.set(ylim=(-.12,1.38),yticks=[0,.5,1])
    g=np.union1d(x,np.linspace(0,1,501));lo.plot(g,PchipInterpolator(x,1000*u)(g),'-',color='#5c975f',lw=1.5,zorder=3)
    lo.plot(x[1:-1],1000*u[1:-1],'o',color='#1f77b4',mec='white',mew=.8,ms=6,zorder=5)
    lo.scatter(x[[0,-1]],[0,0],s=22,facecolors='white',edgecolors='#1f77b4',linewidth=1.2,zorder=5)
    lo.scatter(x[k],1000*u[k],s=130,facecolors='none',edgecolors='#c73535',lw=1.7,zorder=6)
    lo.axhline(50,color='#444444',ls=(0,(4,2)),lw=1.1,zorder=2)
    lo.set(ylim=(-11,96),yticks=[0,50],xticks=[0,.5,1],xticklabels=['0','0.5','1'])
    for q in (ax,lo):
        q.set_xlim(-.025,1.045);q.spines[['top','right']].set_visible(False);q.tick_params(labelsize=15.5,length=3);q.set_axisbelow(True);q.grid(axis='y',color='#e4e7e9',lw=.55)
        if j%2:q.tick_params(labelleft=False)
    ax.set_xticks([0,.5,1]);ax.tick_params(labelbottom=False)
    if j<2:lo.tick_params(labelbottom=False)
    if j%2==0:
        b.text(19/458,1-(top+HU/2)/403,'UCB\n(eV)',rotation=90,ha='center',va='center',fontsize=15.5,linespacing=.95)
        b.text(19/458,1-(top+HU+GAP+HS/2)/403,'$u$\n(meV)',rotation=90,ha='center',va='center',fontsize=15.5,linespacing=.95)
b.text(.55,.03,'Normalized CI-NEB reaction coordinate',ha='center',va='center',fontsize=16.5)
key([Line2D([],[],ls='',marker='*',ms=13,mfc='#f5cb59',mec='#383838',label='UCB maximum'),
     Line2D([],[],ls='',marker='o',ms=10,mfc='none',mec='#c73535',mew=1.7,label='DFT query'),
     Line2D([],[],color='#444444',ls=(0,(4,2)),lw=1.1,label='Threshold')],1-73/H,.765,15.5)
embed(b,462,458)
for x,y,t in [(12,75,'a'),(476,75,'b')]:
    label(x,y,t,21,weight='bold')
page.savefig(OUT/'part_ab.pdf',transparent=True);parts.insert(0,(OUT/'part_ab.pdf',0,796-731))
plt.close(page)

# Row c
from landscape import *
W,CUT,HT=920,468,796;h=HT-CUT;F=4800/W
page=plt.figure(figsize=(W/72,h/72));Y=lambda y:1-(y-CUT)/h
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix'})
def label_c(x,y,s,size=17,**k): page.text(x/W,Y(y),s,ha='center',va='center',fontsize=size,**k)
w=219;top=500;hh=w*(y1-y0)/(x1-x0);left=(74,304,622);bars=(532,850)
label_c(12,483,'c',21,weight='bold')
rows=(('ASE CI-NEB',Uc,eci,src=='CINEB'),('KinetSight ML-NEB',Uk,eks,src=='KS_uniform'),('DFT − MACE force residual',Uk,eks,src=='KS_uniform'))
hold=[]
for n,(tt,P,ee,s) in enumerate(rows):
    q=page.add_axes([left[n]/W,Y(top+hh),w/W,hh/h]);Z,l,m=(rf,fl,fm) if n==2 else ((mu,mu2)[n],lv,em)
    c=q.contourf(xx,yy,Z,levels=l,cmap=m,extend='both');q.contour(xx,yy,Z,levels=l[::2],colors='.25',linewidths=.7);hold.append(c);c.set_edgecolor('face');c.set_linewidth(.3)
    xt=ext2 if n==1 else ext
    q.contourf(xx,yy,xt,levels=[.5,1.5],colors=['white'],alpha=.42,zorder=3);q.contour(xx,yy,xt,levels=[.5],colors='.3',linewidths=1.4,linestyles='--',zorder=4)
    big=s.sum()>50;q.scatter(*U[s].T,marker='x',s=14 if big else 46,c='#263238',lw=.7 if big else 1.4,zorder=5,label='DFT points')
    q.plot(*P.T,'-o',c='#d7191c',ms=5.2,mec='white',mew=.6,lw=1.8,zorder=6,label='Final path');i=int(ee.argmax());q.plot(*P[i],'o',mfc='white',mec='#1f77b4',mew=1.4,ms=8,zorder=7)
    for nme,j,o in (('IS',0,(38,2)),('TS',i,(-39,-15)),('FS',len(P)-1,(-13,31))):
        q.annotate(nme+('' if n==2 else '\n%.2f'%(ee[j]+0.)).replace('-','−'),P[j],xytext=o,textcoords='offset points',ha='center',va='center',fontsize=15.5,linespacing=.9,zorder=8,bbox=dict(boxstyle='round,pad=.13',fc='white',ec='.3',lw=.7),arrowprops=dict(arrowstyle='-',lw=.7,color='.3',shrinkB=4))
    q.set(xlim=(x0,x1),ylim=(y0,y1),xticks=[0,.5,1,1.5,2],yticks=[0,-.5,-1,-1.5]);q.tick_params(labelsize=15.5,length=4,labelleft=n==0);q.set_xticklabels(['0','0.5','1.0','1.5','2.0'])
    label_c(left[n]+w/2,483,tt,18);label_c(left[n]+w/2,top+hh+37,'Projected coordinate 1 (Å)',15.5)
    q.text(.97,.965,('extrapolated','extrapolated\nor 2σ > 0.05 eV','extrapolated')[n],transform=q.transAxes,ha='right',va='top',color='.25',fontsize=15.5,linespacing=.97,style='italic',zorder=8)
    if n<2:q.text(.97,.035,('DFT','MACE + GP')[n],transform=q.transAxes,ha='right',va='bottom',fontsize=15.5,zorder=9,bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.8))
    if n==1:q.legend(loc='upper right',bbox_to_anchor=(1.015,.835),fontsize=15.5,framealpha=.8,edgecolor='none',handlelength=1.5,handletextpad=.4,borderpad=.12,labelspacing=.08).set_zorder(9)
label_c(17,top+hh/2,'Projected coordinate 2 (Å)',15.5,rotation=90)
for x,c,t,tk in ((bars[0],hold[0],'Interpolated energy (eV)',np.arange(-.8,1.6,.4)),(bars[1],hold[2],'Max. atomic force residual (eV/Å)',np.arange(.8,1.8,.2))):
    a_=page.add_axes([x/W,Y(top+hh),10/W,hh/h]);cb=page.colorbar(c,cax=a_,ticks=tk);a_.set_yticklabels([('%.1f'%(v+0. if abs(v)>1e-9 else 0)).replace('-','−') for v in tk]);cb.ax.tick_params(labelsize=15.5,length=3)
    label_c(x+55,top+hh/2,t,15.5,rotation=90)
label_c((left[0]+left[2]+w)/2,top+hh+62,'C–C coupling on Ni(111)',18)
page.canvas.draw();bb=[(t.get_text(),t.get_window_extent()) for t in page.findobj(plt.Text) if t.get_visible() and t.get_text().strip()]
for t,b in bb:
    if b.x0<0 or b.y0<0 or b.x1>page.bbox.width or b.y1>page.bbox.height: print('CLIPPED',t,b)
page.savefig(OUT/'part_c.pdf');parts.insert(0,(OUT/'part_c.pdf',0,0))
import shutil,subprocess
from pypdf import PdfReader,PdfWriter,Transformation
out=PdfWriter();sheet=out.add_blank_page(920,796)
for f,x,y in parts: sheet.merge_transformed_page(PdfReader(f).pages[0],Transformation().translate(x,y))
out.write(OUT/'fig2.pdf')
for f,_,_ in parts: f.unlink()
if shutil.which('pdftoppm'):
    subprocess.run(['pdftoppm','-scale-to-x','6000','-scale-to-y','-1','-png','-singlefile',OUT/'fig2.pdf',OUT/'fig2'],check=True)
