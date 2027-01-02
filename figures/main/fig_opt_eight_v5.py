"""Geometry benchmarks at 180 mm. Reuse the v2 numeric fields verbatim."""
from pathlib import Path
import csv
from decimal import Decimal
import numpy as np
from ase.io import read
from matplotlib.patches import Circle
from plots import plt, ROOT, rows
from fig_profiles_v2 import W, H, frame, palette, highlight, radii

runs = ROOT.parents[1] / 'data/geometry_optimization/mlp_gp_cg_runs'
cases = ['01','02','03','05','06','13','17','12']
starts = ['Original start','MACE-preoptimized start']
names = ['Graphene\nvacancy','Graphene\nepoxide','SrTiO$_3$\nO vacancy','CsPbBr$_3$\ntilt',
         'CO$_2$ on\nCu(100)','Benzene on\nAg(111)','Thiophene\non MoS$_2$','CH$_3$ + CH\non Cu(111)']
colors = ['#777777','#7566C7']
fills = dict(palette, Ti='#81bddb',Sr='#bfce94',Br='#dc9355',Cs='#b7ce85',Pb='#8c8fc9',
             Ag='#cfdae3',Mo='#94b2cc',S='#ecd45b')
sizes = dict(radii, Ti=.95,Sr=1.1,Br=1.14,Cs=1.6,Pb=1.42,Ag=1.44,Mo=1.3,S=1.05)
height = 458


def box(fig,x,y,w,h):
    return frame(fig,x,y*H/height,w,h*H/height)


def text(fig,x,y,t,size=9,**kw):
    fig.text(x/W,y/height,t,ha='center',va='center',fontsize=size,**kw)


def snapshot(fig,x,y,w,h,a,i,view,span):
    ax = box(fig,x,y,w,h)
    half = span/2
    ax.set(xlim=(-half,half),ylim=(-half*h/w,half*h/w))
    centers = [(3.68,6.4,10),(3.69,5.68,10),(1.95,1.96,3.91),(5.87,5.87,2.95),
               (5.19,5.14,18.88),(5.79,5,28.17),(2.2,9.27,16.75),(1.15,4.45,7.02)]
    angle = np.deg2rad(-54 if i==7 else 0)
    c,s = np.cos(angle),np.sin(angle)
    atoms = []
    for u in (-1,0,1):
        for v in (-1,0,1):
            xyz = a.positions + u*a.cell[0] + v*a.cell[1] - centers[i]
            for j,(X,Y,Z) in enumerate(xyz):
                px,py = c*X+s*Y,-s*X+c*Y
                depth = Z
                if view=='side':
                    if abs(py)>2.5: continue
                    py,depth = Z,-py
                if i==2:
                    if abs(Y)>1: continue
                    py,depth = Z,-Y
                if i==3 and abs(Z)>1: continue
                el = a[j].symbol
                r = sizes[el]
                if Z < -4 or abs(px)>half+r or abs(py)>half*h/w+r: continue
                active = (el=='C' and (i>=4 or (i==0 and np.hypot(X,Y)<1.7))) or el=='O' or (i==6 and j==33)
                atoms.append((depth,px,py,r,el,active))
    for depth,px,py,r,el,active in sorted(atoms):
        color = highlight.get(el,fills[el]) if active else fills[el]
        ax.add_patch(Circle((px,py),r,fc=color,ec='#292929' if active else '#657079',lw=.8 if active else .45))
        if i==7 and el=='C' and w>80 and view=='side':
            ax.text(px,py-.15,'C',fontsize=7.1,weight='bold',ha='center',va='center',family='Arial')
    if i in (0,2):
        ax.add_patch(Circle((0,0),.65,fc='white',ec='#353535',ls='--',lw=.8))


def structures(fig,data,mesh):
    for i in ([7] if mesh else range(8)):
        folder = next(runs.glob(cases[i]+'_*'))/'original'
        a = read(folder/'best_true.traj')
        row = next(r for r in data if int(r['system'])==i+1 and r['start']==starts[0]
                   and r['method']=='MLP–GP CG' and (not mesh or r['source_key']=='3x3x1'))
        assert abs(a.get_potential_energy()-float(row['final_energy_eV']))<5e-7
        if mesh:
            initial = read(folder/'POSCAR')
            assert a.get_chemical_formula()=='C2H4Cu64' and list(a.symbols)==list(initial.symbols)
            for k,atoms in enumerate([initial,a]):
                left = 41+k*W/2
                text(fig,left+104,449,('Initial' if k==0 else 'Final')+' state · CH$_3$ + CH/Cu(111)',10,weight='bold')
                for j,view in enumerate(['side','top']):
                    snapshot(fig,left+108*j,375,100,64,atoms,i,view,8.5)
                    text(fig,left+108*j+50,367,view.capitalize()+' view',style='italic')
        else:
            x = 5+i*63.2
            snapshot(fig,x,394,57,57,a,i,'side' if i==6 else 'top',[8,7,8,12,6,7,7.5,8][i])
            text(fig,x+6,445,str(i+1),9,weight='bold',bbox=dict(facecolor='white',edgecolor='#383838',pad=1.2))
            text(fig,x+28.5,380,names[i],linespacing=1.05)


def draw(mesh=False):
    stem = 'fig_opt_kmesh' if mesh else 'fig_opt_eight'
    data = rows(stem+('_v2.csv' if mesh else '_v5_data.csv'))
    for r in data:
        if not mesh:
            r['absolute_delta'] = Decimal(r['absolute_delta'])*1000
            r['unit'] = 'meV'
        if r['start']!='Original start': r['start']=starts[1]
        if r['method']=='MLP–GP': r['method']='MLP–GP CG'
    with (ROOT/(stem+'_v5.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    fig = plt.figure(figsize=(W/72,height/72))
    structures(fig,data,mesh)
    for col,start in enumerate(starts):
        left = 41+W/2*col
        text(fig,left+104,347,start,10,weight='bold')
        for j,y in enumerate([347,178]):
            text(fig,left-31,y,'abcd'[col+2*j],12,weight='bold')
        calls = box(fig,left,198,208,116)
        broken = mesh and col==1
        energy = box(fig,left,34,208,100 if broken else 133)
        x = np.arange(4 if mesh else 8)
        for ax in [calls,energy]:
            ax.set_xlim(-.55,len(x)-.45)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#e4e4e4',lw=.45)
            ax.tick_params(labelsize=9,pad=2,length=3)
            if not mesh: ax.axvline(4.5,ls=(0,(3,3)),lw=.7,color='#696969')
        for pos,title in ([(.5,'optB86b-vdW')] if mesh else [(.31,'PBE'),(.81,'optB86b-vdW')]):
            calls.text(pos,1.03,title,ha='center',va='bottom',fontsize=9,transform=calls.transAxes)
        calls.set_ylabel('DFT calls',fontsize=10,labelpad=2)
        calls.set_yticks(np.arange(6)*50 if mesh or not col else np.arange(5)*15)
        calls.set_ylim(0,285 if mesh or not col else 65)
        ticks = ['1×1×1','3×3×1','7×7×1','9×9×1'] if mesh else x+1
        for ax in (calls,energy): ax.set_xticks(x,ticks)
        for j,method in enumerate(['VASP-CG','MLP–GP CG']):
            subset = [r for r in data if r['start']==start and r['method']==method]
            vals = [int(r['dft_calls']) for r in subset]
            hold = [j==0 and r['different_settings']=='pending' for r in subset]
            for k in np.flatnonzero(hold):
                vals[k]=0
                calls.annotate('running',(k-.2,0),xytext=(0,4),textcoords='offset points',rotation=90,ha='center',va='bottom',fontsize=9,color='#c00000')
            bars = calls.bar(x+(j-.5)*.4,vals,width=.36,color=colors[j],edgecolor='#252525',lw=.85,label=method)
            calls.bar_label(bars,labels=['' if h else str(v) for h,v in zip(hold,vals)],padding=2,fontsize=9)
        calls.legend(loc='lower center',bbox_to_anchor=(.5,1.105),borderaxespad=0,ncol=2,frameon=False,
                     handlelength=1.15,handletextpad=.45,columnspacing=1.5,fontsize=9.5)
        energy.set_xlabel('K-point mesh' if mesh else 'System',fontsize=10,labelpad=2)
        energy.set_ylabel('|ΔE| (meV)',fontsize=10,labelpad=2)
        energy.set_yticks([0,1,2,3,4] if mesh else [0,3,6,9,12])
        energy.set_ylim(0,4.05 if mesh else 12)
        vals = [float(r['absolute_delta']) for r in subset]
        style = dict(width=.48,color=colors[1],edgecolor='#252525',lw=.85)
        wait = [r['different_settings']=='pending' for r in subset]
        bars = energy.bar(x,[0 if p else v for p,v in zip(wait,vals)],**style)
        if broken: bars[0].remove()
        for k,(r,v) in enumerate(zip(subset,vals)):
            if broken and k==0: continue
            if wait[k]:
                energy.annotate('running',(k,0),xytext=(0,4),textcoords='offset points',rotation=90,ha='center',va='bottom',fontsize=9,color='#c00000')
                continue
            label = f'{v:.3f}' if mesh else f'{v:.1f}'
            if r['different_settings']=='True': label+='†'
            energy.annotate(label,(k,v),xytext=(0,3),textcoords='offset points',
                            ha='center',va='bottom',fontsize=9)
        if broken:
            upper = box(fig,left,141,208,26)
            upper.set(xlim=energy.get_xlim(),ylim=(310,320),yticks=[310,320])
            upper.tick_params(labelsize=9,length=3,pad=2)
            for ax,base,edge,dy in [(upper,vals[0],310,.75),(energy,0,4.05,.08)]:
                ax.fill([-.24,-.24,.24,.24],[base,edge-dy,edge+dy,base],
                        fc=colors[1],ec='#252525',lw=.85,clip_on=False)
            upper.text(0,vals[0]+.5,f'{vals[0]:.1f}',ha='center',va='bottom',fontsize=9)
            upper.spines['bottom'].set_visible(False)
            energy.spines['top'].set_visible(False)
            for ax,y in [(upper,0),(energy,1)]:
                for p in [0,1]:
                    ax.plot(p,y,marker=[(-1,-.65),(1,.65)],ms=6,mew=.9,color='#262626',transform=ax.transAxes,clip_on=False)
    for ext in ('png','pdf','svg'):
        fig.savefig(ROOT/f'{stem}_v5.{ext}',dpi=600)
    plt.close(fig)


if __name__=='__main__':
    draw()
