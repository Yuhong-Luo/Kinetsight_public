"""Figure 2 of the main text. Rows a and b: NiCu acquisition records. Row c: projected landscapes from landscape.py."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from PIL import Image
from plot_ch_diffusion_acquisition import make_panel as acquisition
from plot_nicu9_ucb_rounds import make_panel as rounds
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from io import BytesIO

W,H=920,731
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
    buf=BytesIO()
    fig.savefig(buf,dpi=600)
    ax=page.add_axes([left/W,1-459/H,w/W,403/H])
    ax.imshow(Image.open(buf),aspect='auto',interpolation='lanczos')
    ax.axis('off')
    plt.close(fig)

a=acquisition('nicu9')
energy,ucb=a.axes
for ax,y,h in [(energy,45,194),(ucb,265,85)]:
    ax.set_position([77/462,1-(y+h)/403,373/462,h/403])
    ax.tick_params(labelsize=18)
    ax.yaxis.label.set_size(18.5)
    for t in ax.texts:
        if t.get_text():t.set_fontsize(13)
energy.set_title(energy.get_title(loc='left'),loc='left',fontsize=16,pad=10)
energy.set_yticks([0,.5,1,1.5,2])
ucb.texts[0].set_position((12,0))
ucb.xaxis.set_major_formatter(FormatStrFormatter('%g'))
ucb.xaxis.label.set_size(18.5)
embed(a,0,462)
b=rounds()
for j,ax in enumerate(b.axes):
    ax.set_position([(64+203*(j%2))/458,1-(63+161*(j//2)+126)/403,181/458,126/403])
    ax.tick_params(labelsize=13.5)
    ax.set_title(ax.get_title(loc='left'),loc='left',fontsize=14.2,pad=5)
    t=ax.texts[0]
    t.set_fontsize(12)
    t.set_position([(0,-22),(11,3),(4,13),(11,3)][j])
b.texts[0].set_position((.029,.49))
b.texts[1].set_position((.55,.03))
for t in b.texts:t.set_fontsize(16.5)
b.legends.clear()
key([Line2D([],[],ls='',marker='*',ms=13,mfc='#f5cb59',mec='#383838',label='UCB maximum'),
     Line2D([],[],ls='',marker='o',ms=10,mfc='none',mec='#c73535',mew=1.7,label='DFT query')],1-73/H,.776,13.5)
embed(b,462,458)
for x,y,t in [(12,75,'a'),(476,75,'b')]:
    label(x,y,t,21,weight='bold')
ab=BytesIO()
page.savefig(ab,dpi=4800*72/W)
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
    c=q.contourf(xx,yy,Z,levels=l,cmap=m,extend='both');q.contour(xx,yy,Z,levels=l[::2],colors='.25',linewidths=.5);hold.append(c)
    xt=ext2 if n==1 else ext
    q.contourf(xx,yy,xt,levels=[.5,1.5],colors=['white'],alpha=.42,zorder=3);q.contour(xx,yy,xt,levels=[.5],colors='.3',linewidths=1.1,linestyles='--',zorder=4)
    big=s.sum()>50;q.scatter(*U[s].T,marker='x',s=14 if big else 46,c='#263238',lw=.7 if big else 1.4,zorder=5,label='DFT points')
    q.plot(*P.T,'-o',c='#d7191c',ms=5.2,mec='white',mew=.6,lw=1.8,zorder=6,label='Final path');i=int(ee.argmax());q.plot(*P[i],'o',mfc='white',mec='#1f77b4',mew=1.4,ms=8,zorder=7)
    for nme,j,o in (('IS',0,(37,4)),('TS',i,(-37,-13)),('FS',len(P)-1,(-9,36))):
        q.annotate(nme+('' if n==2 else '\n%.2f'%(ee[j]+0.)).replace('-','−'),P[j],xytext=o,textcoords='offset points',ha='center',va='center',fontsize=13,linespacing=.92,zorder=8,bbox=dict(boxstyle='round,pad=.13',fc='white',ec='.3',lw=.7),arrowprops=dict(arrowstyle='-',lw=.7,color='.3',shrinkB=4))
    q.set(xlim=(x0,x1),ylim=(y0,y1),xticks=[0,.5,1,1.5,2],yticks=[0,-.5,-1,-1.5]);q.tick_params(labelsize=14,length=4,labelleft=n==0);q.set_xticklabels(['0','0.5','1.0','1.5','2.0'])
    label_c(left[n]+w/2,483,tt,18);label_c(left[n]+w/2,top+hh+37,'Projected coordinate 1 (Å)',15.5)
    q.text(.97,.965,('extrapolated','extrapolated or 2σ > 0.05 eV','extrapolated')[n],transform=q.transAxes,ha='right',va='top',color='.25',fontsize=12.5,style='italic',zorder=8)
    if n<2:q.text(.97,.035,('Background: DFT','Background: MACE + GP')[n],transform=q.transAxes,ha='right',va='bottom',fontsize=12.5,zorder=9,bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.8))
    if n==1:q.legend(loc='upper right',bbox_to_anchor=(1.,.915),fontsize=12.5,framealpha=.8,edgecolor='none',handlelength=1.5,handletextpad=.4,borderpad=.2,labelspacing=.2).set_zorder(9)
label_c(17,top+hh/2,'Projected coordinate 2 (Å)',15.5,rotation=90)
for x,c,t,tk in ((bars[0],hold[0],'Interpolated energy (eV)',np.arange(-.8,1.6,.4)),(bars[1],hold[2],'Max. atomic force residual (eV/Å)',np.arange(.8,1.8,.2))):
    a_=page.add_axes([x/W,Y(top+hh),10/W,hh/h]);cb=page.colorbar(c,cax=a_,ticks=tk);a_.set_yticklabels([('%.1f'%(v+0. if abs(v)>1e-9 else 0)).replace('-','−') for v in tk]);cb.ax.tick_params(labelsize=14,length=3)
    label_c(x+55,top+hh/2,t,15 if x>700 else 15.5,rotation=90)
label_c(left[1]+w/2,top+hh+62,'C–C coupling on Ni(111)',18)
page.canvas.draw();bb=[(t.get_text(),t.get_window_extent()) for t in page.findobj(plt.Text) if t.get_visible() and t.get_text().strip()]
for t,b in bb:
    if b.x0<0 or b.y0<0 or b.x1>page.bbox.width or b.y1>page.bbox.height: print('CLIPPED',t,b)
c_=BytesIO()
page.savefig(c_,dpi=F*72)
C=Image.open(c_).convert('RGB').crop((0,0,4800,round(h*F)))
A=Image.open(ab).convert('RGB')
k=round(CUT*F)
o=Image.new('RGB',(4800,k+C.height),'white')
o.paste(A.crop((0,0,4800,k)),(0,0))
o.paste(C,(0,k))
o.save(Path(__file__).resolve().parent/'fig2.png',dpi=(600,600))
