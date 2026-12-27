"""Compare the two energy evaluations of each MACE band with Fig. 5."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

root=Path(__file__).resolve().parents[2]
src=root/'data/ts_search'
mace=src/'mace_only_neb'
data=pd.read_csv(mace/'dft_on_mace_path.csv')
summary=pd.read_csv(mace/'dft_on_mace_path_summary.csv',index_col=0)
main=pd.read_csv(root/'figures/main/neb_plot_111_four_systems_source.csv')
ew10=pd.read_csv(src/'gamma_profiles.csv')  # KinetSight: energy-weighted springs, as in Fig. 5
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':9,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
 'xtick.major.width':.7,'ytick.major.width':.7,'axes.axisbelow':True})
names=['C–C coupling on Ni(111)','Cu migration on Ni(111)','C–H activation on NiCu','C$_2$H$_2$ formation on RhCu']
cases=['C-C coupling','Cu migration','NiCu CH activation','RhCu: CH + CH -> C2H2']
fig,axes=plt.subplots(2,2,figsize=(6.5,5.3))
fig.subplots_adjust(left=.092,right=.975,top=.90,bottom=.148,wspace=.32,hspace=.59)
styles=[
 ('DFT CI-NEB','#333333','D',':',1.45,'#ededed',5.2),
 ('KinetSight ML-NEB','#1f78b4','o','-',1.5,'#1f78b4',4.6),
 ('MACE-only','#818181','o','--',1.15,'white',4.3),
 ('DFT on MACE path','#252525','o','-',.95,'#252525',4.1)]
handles=[]
for j,(name,c,m,ls,lw,fill,ms) in enumerate(styles):
    handles.append(Line2D([],[],label=name,color=c,ls=ls,lw=lw,marker=m,ms=ms,
                          mfc=fill,mec=c if j in (0,2) else 'white',mew=.85 if j==2 else .5))
for i,(ax,sys) in enumerate(zip(axes.flat,['I','II','III','IV'])):
    d=data[data.system==sys].sort_values('image')
    assert list(d.image)==list(range(9))
    np.testing.assert_allclose(d.DFT_E0_eV-d.DFT_E0_eV.iloc[0],d.DFT_relative_eV,atol=1e-7)
    ax.grid(axis='y',color='#e6e6e6',lw=.6)
    ax.axhline(0,color='#aaa',lw=.7,zorder=1)
    for j,h in enumerate(handles):
        if j<2:
            method=['CI-NEB','KinetSight ML-NEB'][j]
            p=main[(main.case==cases[i])&(main.method==method)]
            assert list(p.image_index)==list(range(9))
            x,y=p.s_projected.to_numpy(),p.relative_energy_eV.to_numpy()
            if j==1:
                p=ew10[(ew10.system==sys)&(ew10.method=='EW10')].sort_values('image')
                assert list(p.image)==list(range(9))
                x,y=p.projected_coordinate.to_numpy(),p.relative_eV.to_numpy(); print(sys,'KinetSight max',round(y.max(),4))
            if j==0: ci=y.max()
            order=x.argsort()
            xx=np.linspace(x.min(),x.max(),400)
            yy=PchipInterpolator(x[order],y[order])(xx)
        else:
            # Keep image order where the projection doubles back in III and IV.
            x=xx=d.projected_coordinate.to_numpy()
            y=yy=d[['MACE_relative_eV','DFT_relative_eV'][j-2]].to_numpy()
        ax.plot(xx,yy,color=h.get_color(),lw=h.get_linewidth(),ls=h.get_linestyle(),zorder=[3,2,1.6,2.5][j])
        ax.plot(x,y,ls='none',marker=h.get_marker(),ms=h.get_markersize(),mec=h.get_markeredgecolor(),
                mfc=h.get_markerfacecolor(),mew=h.get_markeredgewidth(),zorder=[4,5,3.5,6][j])
    peak=y.max()
    np.testing.assert_allclose([peak,ci],summary.loc[sys,['DFT_on_MACE_path_barrier_eV','DFT_CI_NEB_barrier_eV']],atol=.00051)
    ax.set(xlim=(-.045,1.09 if i==2 else 1.045),xlabel='Projected reaction coordinate',ylabel='Relative energy (eV)')
    ax.set_xticks(np.arange(5)/4,['0','0.25','0.5','0.75','1'])
    ax.margins(y=.085)
    ax.set_yticks([v for v in ax.get_yticks() if ax.get_ylim()[0]<=v<=ax.get_ylim()[1]])
    ax.tick_params(length=3,pad=2)
    ax.text(-.16,1.17,'abcd'[i],transform=ax.transAxes,fontsize=12,weight='bold',va='center')
    ax.text(.5,1.17,names[i],transform=ax.transAxes,fontsize=10,weight='bold',ha='center',va='center')
    ax.text(.478,1.052,f'DFT on MACE path  {peak:.3f} eV  ·  DFT CI-NEB  {ci:.3f} eV',
            transform=ax.transAxes,fontsize=8.1,ha='center',va='center')
fig.legend(handles=handles,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.5,.004),
           handlelength=1.9,handletextpad=.5,columnspacing=1.4)
fig.set_dpi(600)
fig.canvas.draw()
boxes=[]
for t in fig.findobj(Text):
    if not t.get_visible() or not t.get_text(): continue
    b=t.get_window_extent()
    if not b.width: continue
    assert fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max),t.get_text()
    assert not any(b.overlaps(q) for q in boxes),(t.get_text(),b,[q for q in boxes if b.overlaps(q)])
    boxes.append(b)
for ext in ('png','pdf'):
    fig.savefig(root/'figures'/f'S_mace_path_dft.{ext}',dpi=600)
