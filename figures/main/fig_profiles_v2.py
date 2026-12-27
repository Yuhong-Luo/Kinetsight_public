"""Drawing helpers for fig_opt_eight_v3.py (and an earlier layout of the band profiles with uniform springs)."""
from pathlib import Path
import numpy as np
from ase.io import Trajectory
from ase.geometry import find_mic
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from plots import ROOT, rows, plt
from fig_profiles import styles, titles

source = ROOT.parents[1] / 'data/ts_search/four-path-data'
cases = ['CH_diffusion', 'Cu_migration', 'Ni_coupling', 'RhCu-CH+CH-C2H2']
active = [[81,82], [83,84,85], [65,68,64], [0,1]]
counts = [(17,64,420), (7,65,301), (20,73,1827), (23,80,2002)]
palette = dict(Ni='#b4d1df', Cu='#ebcaaa', Rh='#bba6d2', H='white', C='#838e99', O='#ef7768')
highlight = dict(C='#ffda60', Cu='#ffac51', H='#fffef8', O='#ff8175')
radii = dict(Ni=1.21, Cu=1.23, Rh=1.26, C=.61, O=.58, H=.39)
W, H = 180*72/25.4, 656


def frame(fig, x, y, w, h):
    ax = fig.add_axes([x/W,y/H,w/W,h/H])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#383838')
        spine.set_linewidth(.65)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def snapshot(fig, x, y, a, i, side):
    w, h = 65, 44 if side else 52
    scale = [9.5, 6.55, 10.3, 10][i]
    ax = frame(fig,x,y,w,h)
    ax.set(xlim=(-w/2/scale,w/2/scale), ylim=(-h/2/scale,h/2/scale))
    # Give the enlarged H outlines headroom without moving any atoms.
    if side and i in (0,3):
        ax.set_ylim(np.array(ax.get_ylim()) + (.28 if i==0 else .11))
    angle = np.deg2rad([0,-27,-35,-60][i])
    c,s = np.cos(angle),np.sin(angle)
    center = np.array([[6.3,1.6,16], [3.2,4.3,8.45], [2.3,4.65,7.35], [2.95,4.65,7.3]][i])
    objects = []
    for u in range(-1,2):
        for v in range(-1,2):
            xyz = a.positions + u*a.cell[0] + v*a.cell[1] - center
            for j,(X,Y,Z) in enumerate(xyz):
                px,py = c*X+s*Y,-s*X+c*Y
                if side:
                    if abs(py)>2.65: continue
                    py,depth = Z,-py
                else:
                    depth = Z
                el = a[j].symbol
                r = .46 if el=='H' and i in (0,3) else radii[el]
                if abs(px)>w/2/scale+r or abs(py)>h/2/scale+r or Z < -3.7: continue
                hot = j in active[i] and u==v==0
                if i in (0,3) and el=='H':
                    hot = True
                objects.append((hot,depth,px,py,el,r))
    for hot,depth,px,py,el,r in sorted(objects):
        color = highlight[el] if hot else palette[el]
        ax.add_patch(Circle((px,py),r,facecolor=color,edgecolor='#292929' if hot else '#657079',
                            lw=.85 if hot else .45))
        if i==3 and el=='Rh':
            # Keep Rh on the exposed part of the site in each projection.
            y_rh = py if side else (.32 if a.info['image']==8 else -.82)
            ax.text(px,y_rh,'Rh',fontsize=7.1,weight='bold',ha='center',va='center',family='Arial')
        if hot:
            if i==3 and not side and el=='C' and a.info['image']!=8:
                # The two C–H bonds are nearly normal to the surface.
                sign = np.sign(px)
                direction = 1 if a.info['image']==4 else -1
                ax.annotate('C',(px+sign*.45,py+direction*.38),(sign*2.53,py+direction*.95),
                            fontsize=7.1,weight='bold',family='Arial',ha='center',va='center',
                            arrowprops=dict(arrowstyle='-',lw=.7,shrinkB=0,shrinkA=1),
                            bbox=dict(facecolor='#ffda60',edgecolor='none',pad=.25))
                continue
            if not side and el=='O' and a.positions[68,2]-a.positions[64,2]>.9 and a.get_distance(64,68)<1.1:
                # The O and H nuclei coincide in the top projection.
                ax.annotate('O',(px,py+.38),(px,py+1.55),ha='center',va='center',
                            fontsize=8,weight='bold',arrowprops=dict(arrowstyle='-',lw=.7),
                            bbox=dict(facecolor='white',edgecolor='none',pad=.3))
                continue
            ax.text(px,py,el,fontsize=7.1,weight='bold',ha='center',va='center',fontfamily='Arial')
    assert sum(o[0] for o in objects)==len(active[i])+[1,0,0,2][i]


def main():
    data = rows('neb_plot_111_four_systems_source.csv')
    mapped = rows(source/'mapped_path_points.csv')
    peaks = rows(source/'peak_checks.csv')
    bands = {(a.info['source_case'],a.info['image']):a for a in
             Trajectory(source/'final-bands-and-target-observations.traj')
             if a.info['record']=='final_band' and a.info['method']=='direct'}
    fig = plt.figure(figsize=(W/72,H/72))
    for i,(case,title) in enumerate(titles.items()):
        left = 36+i%2*W/2
        base = H-(i//2+1)*H/2+33
        if i<2: title += '(111)'
        def label(x,y,t,fs=9,**kw):
            fig.text((left+x)/W,(base+y)/H,t,fontsize=fs,ha='center',va='center',**kw)
        label(-27,284,'abcd'[i],12,weight='bold')
        label(106,284,title,10,weight='bold')
        label(-9,249,'Side view',rotation=90)
        label(-9,196,'Top view',rotation=90)
        ax = frame(fig,left,base,212,142)
        ax.set(xlim=(-.045,1.045),ylim=[(-1.13,1.1),(-.15,.64),(-.68,1.55),(-1.83,.98)][i])
        ax.set_xticks(np.arange(5)/4,['0','0.25','0.5','0.75','1'])
        ax.set_yticks([[-1,-.5,0,.5,1],[0,.2,.4,.6],[0,.5,1,1.5],[-1.5,-1,-.5,0,.5]][i])
        ax.tick_params(labelsize=9,pad=2,length=3)
        ax.set_xlabel('Projected reaction coordinate',fontsize=10,labelpad=2)
        ax.set_ylabel('Energy (eV)',fontsize=10,labelpad=2)
        ax.set_axisbelow(True)
        ax.grid(color='#e4e4e4',lw=.45)
        handles = []
        for j,(method,(color,ls,marker)) in enumerate(styles.items()):
            points = [r for r in data if r['case']==case and r['method']==method]
            assert [int(r['image_index']) for r in points]==list(range(9))
            x,y = np.array([(float(r['s_projected']),float(r['relative_energy_eV'])) for r in points]).T
            check = peaks[3*i+[1,2,0][j]]
            np.testing.assert_allclose([x[y.argmax()],max(y)],[float(check['peak_projected_coordinate']),float(check['band_barrier_eV'])])
            if j<2: assert int(check['training_structures'])==counts[i][j]
            order = x.argsort()
            xs = np.linspace(x.min(),x.max(),400)
            line = dict(color=color,ls=ls,lw=2)
            symbol = dict(marker=marker,ms=[8,7,6.6][j],mfc=[color,color,'#ededed'][j],mec='#242424',mew=.65)
            ax.plot(xs,PchipInterpolator(x[order],y[order])(xs),**line)
            ax.plot(x,y,ls='none',zorder=3,**symbol)
            handles.append(Line2D([],[],label=f'{method}  {max(y):.3f} eV [{counts[i][j]}]',**line,**symbol))
        band = [bands[cases[i],k] for k in range(9)]
        shifts = np.array([find_mic(a.positions-band[0].positions,a.cell,a.pbc)[0] for a in band])
        np.testing.assert_allclose(x,(shifts*shifts[-1]).sum((1,2))/(shifts[-1]**2).sum(),atol=1e-8)
        ref = [r for r in mapped if r['system']==check['system'] and r['method']=='Direct CI-NEB']
        np.testing.assert_allclose(y,[float(r['relative_energy_eV']) for r in ref])
        for col,(k,caption) in enumerate(zip([0,y.argmax(),8],['Initial state','Transition state','Final state'])):
            pos = col*73.5
            snapshot(fig,left+pos,base+227,band[k],i,True)
            snapshot(fig,left+pos,base+170,band[k],i,False)
            label(pos+32.5,163,caption,9,style='italic')
            anchor = [11, [106,106,77,74][i],201][col]
            ax.annotate('',xy=(x[k],y[k]),xytext=(anchor/212,157/142),textcoords='axes fraction',
                        arrowprops=dict(connectionstyle='angle,angleA=29,angleB=90' if i==3 and col==1 else 'arc3',arrowstyle='-|>',color='#161616',lw=.9,ls=(0,(3,2)),shrinkB=5.3),
                        annotation_clip=False)
        ax.legend(handles=handles,loc=['lower left','lower right','lower right','center right'][i],
                  bbox_to_anchor=[(0,0),(1,0),(1,0),(.94,.55)][i],fontsize=8 if i==3 else 9,handlelength=1.4 if i==3 else 1.75,
                  labelspacing=.24,handletextpad=.55,borderaxespad=.28,borderpad=.27,framealpha=1,fancybox=False)
    for ext in ('png','pdf','svg'):
        fig.savefig(ROOT/f'fig_profiles_v2.{ext}',dpi=600)
    plt.close(fig)


if __name__=='__main__':
    main()
