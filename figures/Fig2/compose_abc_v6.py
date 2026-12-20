"""Reflow ABC from the original CSV plots and archived map artwork."""
from compose_abc import ROOT, plt, Image, ET, NS, FormatStrFormatter
from plot_ch_diffusion_acquisition import make_panel as acquisition
from plot_nicu9_ucb_rounds import make_panel as rounds
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from io import BytesIO

W,H=920,731
plt.rcParams.update({'font.family':'Arial','font.size':13})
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
key([Line2D([],[],color=c,marker=m,ms=9,ls='',label=t) for c,m,t in
    [('#1f77b4','o','NEB images (a)'),('#007481','s','Prior DFT, projected (a)'),('#d62728','D','Selected DFT sample (a)')]],1-40/H)
def embed(fig,left,w):
    fig.set_size_inches(w/72,403/72)
    fig.canvas.draw()
    for t in fig.findobj(plt.Text):
        if t.get_visible() and t.get_text() and t.get_window_extent().width>1:
            box=t.get_window_extent()
            assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,t.get_text()
    buf=BytesIO()
    fig.savefig(buf,dpi=400)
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
    t.set_position([(0,-18),(9,3),(6,10),(9,3)][j])
b.texts[0].set_position((.029,.49))
b.texts[1].set_position((.55,.03))
for t in b.texts:t.set_fontsize(16.5)
b.legends.clear()
key([Line2D([],[],ls='',marker='*',ms=12,mfc='#f5cb59',mec='#383838',label='UCB maximum'),
     Line2D([],[],ls='',marker='o',ms=10,mfc='white',mec='#c73535',label='DFT query')],1-73/H,.776,13.5)
embed(b,462,458)
for x,y,t in [(12,75,'a'),(476,75,'b'),(12,483,'c')]:
    label(x,y,t,21,weight='bold')

# Retain the three archived maps and both original colour scales.
art=Image.open(ROOT/'panel_C.png')
scale=art.width/850
top,bottom=15.659766,193.866668
def strip(x0,x1,left):
    im=art.crop(tuple(round(v*scale) for v in (x0,top-.7,x1,bottom+.7)))
    ax=page.add_axes([left/W,1-686/H,(x1-x0)*1.04/W,187/H])
    ax.imshow(im,aspect='auto',interpolation='lanczos')
    ax.axis('off')
strip(6,667,26)
for j,t in enumerate(['ASE CI-NEB','KinetSight ML-NEB','GP force residual']):
    label(137+223.658971*1.04*j,483,t,18)
svg=ET.parse(ROOT/'panel_C.svg')
for n,x0,left,caption in [(4,676,725,'shared projected energy'),(5,779,823,'max force residual (eV/Å)')]:
    strip(x0,x0+10,left)
    group=svg.find(f".//*[@id='axes_{n}']")
    for t in group.iter(f'{{{NS}}}text'):
        if t.text==caption:continue
        y=499+(float(t.get('y'))-4.94-top+.7)*187/(bottom-top+1.4)
        label(left+36,y,t.text,15.5)
    label(left+73,592,caption,15.5,rotation=90)
label(370,710,'C–C coupling on Ni(111)',18)
page.savefig(ROOT/'figure_ABC_v6.png',dpi=3200*72/W)
