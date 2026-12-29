"""Draw figure 8 (fig:sqed-phases) from the radial solutions and extrapolations in ../data.

Reads only data/branches.csv and data/limits.csv. Usage:
    python make_figure.py [OUTPUT_FOLDER]
writes OUTPUT_FOLDER/sqed_phase_diagram.pdf (default: ../figures).
"""
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

BASE=Path(__file__).resolve().parents[1]
BLUE, RED, GRAY='#1F4E9C','#C44E52','#555555'
STRIPS=[(-3.75,-3.0),(-2.6,4.6),(5.,5.75)]
LEFT=-6.8
LEVELS=[.01,.05,.20]


# Convert the limiting quartic couplings into the two separate strips.
def ordinate(u):
    return -3.375 if u==0 else 5.375 if np.isinf(u) else np.log10(u)


# Interpolate in sqrt(1-m/mc), which resolves the bifurcation at the origin.
def field(data, y):
    u=np.unique(data['ratio'])
    core=u[1:-1]
    series=[data[data['ratio']==v] for v in u]
    logs=np.log10([r['mc'][0] for r in series])
    values=np.array([np.r_[r['alpha'],.5] for r in series])
    xi=np.sqrt(1-np.r_[series[0]['fraction'],1.])[::-1]
    if y[-1]<-2.9 or y[0]>4.9:
        i=0 if y[-1]<-2.9 else -1
        boundary=np.full_like(y,logs[i])
        alpha=np.tile(values[i],(len(y),1))
    else:
        boundary=PchipInterpolator(np.log10(core),logs[1:-1])(y)
        alpha=PchipInterpolator(np.log10(core),values[1:-1])(y)
    x=np.linspace(-6,-2,1600)
    image=np.empty((len(y),len(x),3))
    paths=np.empty((len(y),len(LEVELS)))
    for j,(b,row) in enumerate(zip(boundary,alpha)):
        f=10**(x-b)
        a=PchipInterpolator(xi,row[::-1])(np.sqrt(np.maximum(1-f,0)))
        rgb=np.array(to_rgb(BLUE))
        image[j]=1-.75*np.clip(1-2*a[:,None],0,1)*(1-rgb)
        image[j,f>=1]=1-.13*(1-np.array(to_rgb(RED)))
        # Interpolate the contour inversely using only the monotone section.
        ok=np.r_[np.diff(row)>0, True]
        paths[j]=b+np.log10(1-PchipInterpolator(row[ok],xi[::-1][ok])(LEVELS)**2)
    return x,image,paths,boundary


# Draw one strip without any interpolation across a break in the coupling axis.
def paint(ax,rows,lower,upper):
    y=np.linspace(lower,upper,max(50,int((upper-lower)*100)))
    xs,rgb,paths,boundary=field(rows,y)
    ax.imshow(rgb,origin='lower',extent=(xs[0],xs[-1],lower,upper),
              aspect='auto',interpolation='bilinear',zorder=1)
    ax.add_patch(Rectangle((LEFT,lower),.8,upper-lower,facecolor='white' if lower>4.9 else BLUE,
                           alpha=1 if lower>4.9 else .55,lw=0,edgecolor=GRAY,
                           hatch='////' if lower>4.9 else None,zorder=1))
    ax.plot([-6,-6],[lower,upper],color=BLUE,lw=2.1,solid_capstyle='butt')
    for path in paths.T:
        ax.plot(path,y,color=BLUE,lw=.58,dashes=(1.2,.9))
    ax.plot(boundary,y,lw=1.03,color='k',solid_capstyle='butt',zorder=3)


# Locate finite-grid symbols directly on the boundary and add the four fit estimates.
def points(ax,rows,fits):
    for r in fits:
        u=r['ratio']
        m=rows[rows['ratio']==u]['mc'][0]
        y=ordinate(u)
        ax.plot(np.log10(m),y,'ko',ms=3.1,zorder=5)
        if u in (0,1,100,np.inf):
            ax.plot(np.log10(r['mc']),y,'o' if u in (0,np.inf) else 's',mfc='white',mec='k',
                    mew=.8,ms=3.2,zorder=6)


# Retain the separate Higgs and limiting-coupling rows of the printed figure.
def axes(ax):
    ax.set(xlim=(LEFT,-2),ylim=(-3.75,5.75))
    for side in ['right','top']:
        ax.spines[side].set_visible(False)
    for a,b in [(-3,-2.6),(4.6,5)]:
        ax.plot([LEFT,LEFT],[a,b],color='white',lw=2,clip_on=False)
        for y in [a,b]:
            ax.plot([LEFT-.024,LEFT+.024],[y-.055,y+.055],color='black',lw=.65,clip_on=False)
    for x in [-6.024,-5.976]:
        ax.plot([x-.02,x+.02],[-3.94,-3.56],color='black',lw=.65,clip_on=False)
    ax.set_xticks(range(-6,-1),[rf'$10^{{{i}}}$' for i in range(-6,-1)])
    ax.set_xticks([k+np.log10(j) for k in range(-6,-2) for j in range(2,10)],minor=True)
    ax.tick_params(axis='x',which='minor',length=2)
    ax.set_yticks([-3.375,*range(-2,5),5.375],
                  [r'$0$ ($\lambda_4=\infty$)']+
                  [rf'$10^{{{i}}}$' if i not in (0,1) else f'${10**i}$' for i in range(-2,5)]+
                  [r'$\infty$ ($\lambda_4=0$)'])
    ax.set_xlabel(r'scalar mass $m/\lambda$ (Coulomb phase)',labelpad=3)
    ax.set_ylabel(r'$\lambda/\lambda_4$',labelpad=0)
    ax.text(-6.4,-4.04,'Higgs',ha='center',va='top')


# Explain which quantities are computed at finite spacing, and which are fitted.
def labels(ax):
    center=dict(ha='center',va='center')
    box=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.8)
    ax.text(-6.4,.8,'TQM$_2$\n'+r'$\alpha_{\rm IR}\in\{0,1\}$',color='white',**center)
    ax.text(-6.4,5.375,r'needs $|\phi|^6$',fontsize=8,bbox=box,**center)
    ax.text(-6.073,2.5,r'critical TQM$_2$',color='white',rotation=90,fontsize=8,**center)
    ax.text(-5.83,.8,r'$\mathsf{C}_\pi$ broken'+'\n'+r'$\alpha_{\rm IR}\oplus(1-\alpha_{\rm IR})$'
            +'\n'+r'$\to$ TQM$_2$ as $m\to0$',color='white',ha='left',va='center',linespacing=1.3)
    for x,value in zip([-5.32,-4.61,-3.98],LEVELS):
        ax.text(x,3.46,rf'$\alpha_{{\rm IR}}={value:g}$',rotation=90,fontsize=8,color=BLUE,bbox=box,**center)
    ax.text(-2.48,.6,r'$\mathsf{C}_\pi$-symmetric line'+'\n'+r'$\alpha_{\rm IR}=\frac{1}{2}$',
            color=RED,linespacing=1.35,**center)
    ax.annotate(r'$m_c$ (pitchfork)',xy=(-2.99,-1),xytext=(-2.04,-1.75),ha='right',va='center',
                fontsize=8,arrowprops=dict(arrowstyle='-',color='k',lw=.5,shrinkA=2,shrinkB=3))
    ax.text(-2.03,5.375,r'$N_f=\infty$, tube $\lambda\epsilon=e^{-4}$',ha='right',va='center',fontsize=8)
    handles=[Line2D([],[],marker=m,ms=3.2,mfc=c,mec='k',mew=.8,ls='none')
             for m,c in [('o','k'),('o','white'),('s','white')]]
    legend=ax.legend(handles,[r'$m_c$, $n_\varphi=24$, $h=0.2$','continuum fit, 8 lattices','continuum fit, 4 lattices'],
                     loc='upper right',bbox_to_anchor=(1,.914),fontsize=8,handlelength=1,handletextpad=.5,
                     borderpad=.25,borderaxespad=0,labelspacing=.3,frameon=True,facecolor='white',
                     edgecolor='none',framealpha=.87)
    legend.set_zorder(9)


# Save a 6.3-inch PDF, preserving vector type, boundaries and symbols.
def draw(folder=BASE/'figures'):
    plt.rcParams.update({'text.usetex':False,'mathtext.fontset':'cm','font.family':'serif',
                         'font.serif':['cmr10'],'axes.formatter.use_mathtext':True,'font.size':8.6,
                         'axes.labelsize':9.6,'axes.linewidth':.8,'pdf.fonttype':42,'hatch.linewidth':.6})
    data=np.genfromtxt(BASE/'data/branches.csv',delimiter=',',names=True)
    rows=data[data['outer']==22]
    fits=np.genfromtxt(BASE/'data/limits.csv',delimiter=',',names=True)
    fig=plt.figure(figsize=(6.3,6.3*262/472))
    ax=fig.add_axes([66/472,40/262,393/472,216/262])
    for strip in STRIPS:
        paint(ax,rows,*strip)
    points(ax,rows,fits)
    axes(ax)
    labels(ax)
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'sqed_phase_diagram.pdf',dpi=300,metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE/'figures')
