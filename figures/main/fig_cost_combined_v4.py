"""Shared-scale DFT cost panels using the two v2 benchmark series."""
from matplotlib.patches import Patch
from plots import ROOT, rows, plt

cases = ['C-C coupling','Cu migration','NiCu CH activation','RhCu coupling']
titles = ['C–C coupling\non Ni(111)','Cu migration\non Ni(111)','C–H activation\non NiCu',
          'C$_2$H$_2$ formation\non RhCu']
label_colors = ['#4f97b5','#76a776','#c77f43','#9275aa']
colors = ['#3787aa','#5c975f','#ba6b2e','#815fa0']
methods = ['KinetSight','CatLearn ML-NEB','ASE CI-NEB']
ci_style = dict(fc='#CFCFCF',ec='#888888',lw=.55)
width, height = 180*72/25.4, 115*72/25.4


def main():
    calls = {(r['group'],r['case'],int(r['x']),r['method']):int(r['dft_calls'])
             for r in rows('benchmark_calls_converged_source.csv') if r['converged']=='True'}
    # EW10×, job 23302472, including endpoints as in fig_images_v2.
    ew = next(r for r in rows('source_data.csv') if r['setting']=='10×')
    assert ew['converged']=='True' and int(ew['dft_training_structures'])==81
    calls['images',cases[3],7,methods[0]] = int(ew['dft_training_structures'])
    fig = plt.figure(figsize=(width/72,height/72))

    def label(x,y,t,size=9,**kw):
        fig.text(x/width,y/height,t,ha='center',va='center',fontsize=size,**kw)

    for row,(group,ticks) in enumerate([('kpoints',[111,331,771,991]),('images',[7,9,15,23])]):
        base = 190 if row==0 else 47
        label(8,base+50.5,'DFT calls',10,weight='bold',rotation=90)
        label(19,base+50.5,'9 images' if row==0 else '1×1×1 mesh',9,rotation=90)
        label(273,base-21,'K-point mesh (n × n × 1)' if row==0 else 'Number of images',10)
        for col,(case,color) in enumerate(zip(cases,colors)):
            left = 43+117*col
            if row==0: label(left+55,313,titles[col],10,weight='bold',linespacing=1.05)
            label(left+4,base+108,'abcdefgh'[4*row+col],12,weight='bold')
            ax = fig.add_axes([left/width,base/height,110/width,101/height])
            ax.set(xlim=(-.5,3.5),ylim=(0,145))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('#383838')
                spine.set_linewidth(.65)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#e4e4e4',lw=.45)
            ax.set_xticks(range(4),ticks if row else [1,3,7,9])
            ax.set_yticks([0,25,50,75,100])
            ax.tick_params(labelsize=8.5,length=2.5,pad=1.5)
            if col: ax.tick_params(axis='y',left=False,labelleft=False)
            ax.plot(0,116/145,transform=ax.transAxes,marker=[(-1,-.55),(1,.55)],
                        ms=4,mew=.7,color='#888888',clip_on=False)
            for j,x in enumerate(ticks):
                values = [calls.get((group,case,x,m)) for m in methods]
                assert (values[2] is None)==(row==0 and j>0)
                assert (values[1] is None)==(col==2 and x==771)
                triple = values[2] is not None
                bar_width, step = (.24, .285) if triple else (.32, .38)
                for k,n in enumerate(values):
                    if n is None and k==2:
                        continue
                    pos = j + step*(k-(1 if triple else .5))
                    broken = k==2 or n is None
                    h = 125 if broken else n
                    if k==2:
                        style = ci_style
                    elif n is None:
                        style = dict(fc='white',ec=color,lw=.85,hatch='///',ls='--')
                    else:
                        style = dict(fc=color if k==0 else 'white',ec=color,lw=.85,alpha=.8 if k==0 else 1)
                    ax.bar(pos,h,bar_width,**style)
                    if broken:
                        half = bar_width/2 + .02
                        ax.plot([pos-half,pos+half],[114,118],lw=1.8,color='white',solid_capstyle='butt')
                    if k==2:
                        ax.text(j+.45,h+2,str(n),fontsize=7,ha='right',va='bottom',
                                color='#555555',weight='normal')
                    else:
                        lift = 10 if k==1 and not broken and n-values[0]<10 else 0
                        offset = (.09 if n>=100 else .035) if triple else 0
                        ax.text(pos-offset,h+2+lift,'160+' if n is None else str(n),
                                fontsize=7,ha='center',va='bottom',color=label_colors[col])
    handles = [Patch(fc='#aaa',ec='#777',label='KinetSight'),
               Patch(fc='white',ec='#555',label='CatLearn ML-NEB'),
               Patch(label='CI-NEB (axis break)',**ci_style),
               Patch(fc='white',ec='#555',ls='--',hatch='///',label='Unconverged CatLearn')]
    fig.legend(handles=handles,ncol=4,loc='lower center',frameon=False,fontsize=9.5,
               handlelength=1.65,handletextpad=.55,columnspacing=1.7,bbox_to_anchor=(.5,-.002))
    for ext in ('pdf','svg'):
        fig.savefig(ROOT/f'fig_cost_combined_v4.{ext}',dpi=600)
    # Round to the nearest pixel instead of truncating the canvas.
    fig.set_size_inches(round(width*600/72)/600, round(height*600/72)/600)
    fig.savefig(ROOT/"fig_cost_combined_v4.png",dpi=600)
    plt.close(fig)


if __name__=='__main__':
    main()
