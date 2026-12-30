"""Full benzene/Ag(111) relaxation trajectory (job 80557) and three selected step windows."""
import json
from pathlib import Path
from plots import plt, ROOT
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Same step-zero references and cycle boundaries as bayesian_opt_schematic/plot_selected_steps.py.
HERE = ROOT
ENERGY_CUTOFF, FORCE_CUTOFF = .08, .08

BLUE, ORANGE, RED = "#2f86b7", "#d47c32", "#ef7768"
GREEN, PURPLE, BAND = "#5c975f", "#7566C7", "#b4d1df"
TABLE = HERE / "benzene_ag111_trajectory.csv"
WINDOWS = [(0, 20), (20, 34), (34, 47)]


def draw_window(top, bottom, data, start, end, mace_axis=None):
    rows = data[(data["step"] >= start) & (data["step"] <= end)]
    geometries = rows[rows["state"] != "refit"]
    dft = geometries[np.isfinite(geometries["dft_eV"])]
    # Keep the step-0 energy references for every window, as in the overview.
    reference = data["dft_eV"][0]
    if mace_axis is None:
        mace_axis = top
    mace_axis.plot(geometries["step"], geometries["mace_eV"] - data["mace_eV"][0],
                   color=ORANGE, ls=(0, (4, 2)), lw=1.5)
    top.scatter(dft["step"], dft["dft_eV"] - reference, marker="D",
                s=36, color=RED, edgecolor="#242424", lw=.65, zorder=5)
    for cycle in np.unique(rows["cycle"]):
        block = rows[rows["cycle"] == cycle]
        # A boundary can contain the old trial and the prediction following refit.
        x = block["step"]
        prediction = block["gp_eV"] - reference
        if len(x) > 1:
            uncertainty = block["energy_unc_eV"]
            top.fill_between(x, prediction-uncertainty, prediction+uncertainty,
                             color=BAND, alpha=.6, lw=0)
            top.plot(x, prediction, color=BLUE, lw=1.5, zorder=3)
        for field, cutoff, color in (("energy_unc_eV", ENERGY_CUTOFF, GREEN),
                                     ("force_unc_eV_per_A", FORCE_CUTOFF, PURPLE)):
            y = 100 * block[field] / cutoff
            bottom.plot(x, y, color=color, lw=1.5)
            if block["state"][0] == "refit":
                previous = rows[(rows["step"] == x[0]) & (rows["state"] == "trial")][0]
                bottom.vlines(x[0], y[0], 100 * previous[field] / cutoff, color=color, ls=":", lw=.9)
                bottom.plot(x[0], y[0], marker="s", ms=4.5, color=color, mfc="white", zorder=5)
    bottom.axhline(100, color="#696969", ls=(0, (3, 3)), lw=.7)
    bottom.set(xlim=(start-.05*(end-start), end+.05*(end-start)), ylim=(-14,118),
               yticks=[0,50,100], xticks=[start, (start+end)//2, end])
    top.tick_params(labelbottom=False, bottom=False)
    for ax in (top, bottom):
        ax.grid(axis="y", color="#e4e4e4", lw=.45)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9, length=2.5, width=.65, pad=2)


def label_energy_and_uncertainty(energy, uncertainty):
    for axis, title in ((energy, "ΔE (eV)"), (uncertainty, "Uncertainty\n(% cutoff)")):
        axis.annotate(title, (0, .5), xycoords="axes fraction",
                      xytext=(-33, 0), textcoords="offset points",
                      rotation=90, ha="center", va="center", fontsize=10)


def main():
    data = np.genfromtxt(TABLE,names=True,delimiter=',',dtype=None,encoding='utf-8')
    history = json.loads((ROOT.parents[1]/'data/geometry_optimization/mlp_gp_cg_runs/13_benzene_ag111/original/history.json').read_text())
    dft = data[np.isfinite(data['dft_eV'])]
    assert list(dft['step'])==[0,20,34,47] and history[-1]['converged']
    np.testing.assert_array_equal(dft['dft_eV'],[r['true_energy'] for r in history])
    records = [r for h in history[1:] for r in h['surrogate_records']]
    for field,key in [('gp_eV','energy'),('energy_unc_eV','uncertainty'),('force_unc_eV_per_A','force_uncertainty')]:
        np.testing.assert_array_equal(data[field],[r[key] for r in records])
    assert history[1]['reason'].startswith('force_uncertainty')
    assert all(h['reason'].startswith('cg_precision_loss') for h in history[2:])
    width, height = 180*72/25.4, 430
    fig = plt.figure(figsize=(width/72,height/72))

    def panel(x,y,w,h):
        ax = fig.add_axes([x/width,y/height,w/width,h/height])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.65)
            spine.set_color('#383838')
        return ax

    energy = panel(46,278,454,109)
    unc = panel(46,207,454,63)
    draw_window(energy,unc,data,0,47)
    label_energy_and_uncertainty(energy,unc)
    energy.set(ylim=(-.125,.175),yticks=[-.1,-.05,0,.05,.1,.15],xlim=unc.get_xlim())
    unc.set_xticks([0,10,20,30,40,47])
    labels = ['Force uncertainty > cutoff','CG precision loss','CG precision loss\nDFT converged']
    for r,label in zip(dft[1:],labels):
        step = r['step']
        energy.annotate(f'Step {step}\n{label}',(step,r['dft_eV']-dft['dft_eV'][0]),
                        xytext=(43.4 if step==47 else step, .026),textcoords='data',va='bottom',ha='center',
                        fontsize=9,linespacing=1.05,arrowprops=dict(arrowstyle='->',lw=.8,shrinkB=5,color='#353535'))
    for j,(start,end) in enumerate(WINDOWS):
        left = 46+j*162
        bottom = panel(left,32,130,46)
        top = panel(left,87,130,52 if j else 81)
        mace = top
        if j:
            mace = panel(left,146,130,22)
            mace.set(ylim=(.134,.150),yticks=[.14],xticks=[])
            mace.tick_params(labelsize=9,length=2.5,pad=2)
            top.set(ylim=(-.086,-.046),yticks=[-.08,-.06])
            mace.spines['bottom'].set_visible(False)
            top.spines['top'].set_visible(False)
            for ax,edge in [(mace,0),(top,1)]:
                for p in [0,1]:
                    ax.plot(p,edge,transform=ax.transAxes,clip_on=False,
                            marker=[(-1,-.55),(1,.55)],ms=5,mew=.8,color='#222')
        else:
            top.set(ylim=energy.get_ylim(),yticks=[-.1,0,.1])
            label_energy_and_uncertainty(top,bottom)
        draw_window(top,bottom,data,start,end,mace)
        for ax in (top,mace): ax.set_xlim(bottom.get_xlim())
        mace.set_title(f'Step {end}',fontsize=10,weight='bold',pad=5)
    fig.text(.535,.012,'Surrogate relaxation step',ha='center',fontsize=10)
    for letter,y in zip('ab',[388,173]):
        fig.text(.012,y/height,letter,weight='bold',fontsize=12)
    handles = [Line2D([],[],marker='D',color=RED,mec='#242424',mew=.65,ls='',ms=6,label='DFT'),
               Line2D([],[],color=GREEN,lw=1.5,label='Energy uncertainty'),
               Line2D([],[],color=ORANGE,ls=(0,(4,2)),lw=1.5,label='MACE'),
               Line2D([],[],color=PURPLE,lw=1.5,label='Force uncertainty'),
               Line2D([],[],color=BLUE,lw=1.5,label='MACE + GP'),
               Line2D([],[],color='#696969',ls=(0,(3,3)),lw=.7,label='Cutoff'),
               Patch(facecolor=BAND,alpha=.6,label='GP energy uncertainty'),
               Line2D([],[],color='#555',ls=':',marker='s',mfc='white',ms=4.5,label='After GP refit')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,1.002),ncol=4,frameon=False,
               fontsize=9.5,handlelength=1.9,handletextpad=.5,columnspacing=1.55)
    fig.canvas.draw()
    from matplotlib.text import Text
    from matplotlib.font_manager import findfont, FontProperties
    assert 'Times New Roman' in findfont(FontProperties(family='Times New Roman'), fallback_to_default=False)
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent()
            if b.width > 1: assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height, t.get_text()
    for ext in ('png','pdf','svg'):
        fig.savefig(ROOT/f'fig_relax_trace_v4.{ext}',dpi=600)
    plt.close(fig)


if __name__=='__main__':
    main()
