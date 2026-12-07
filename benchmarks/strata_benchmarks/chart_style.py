"""Dark social-chart style shared by the chart suite (colors, fonts, collision-aware min / max labels)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator
BG, FG, MUTED, GRID = '#0b1220', '#f4f7fc', '#acbcd2', '#29384c'
BLUE, GREEN = '#85b8ff', '#55e0c1'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': FG, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'svg.fonttype': 'none', 'savefig.facecolor': BG})

def _collides(ax,box,lines):
 """True if a label's display box overlaps another label/note on the axes or passes over a curve."""
 grown=box.expanded(1.06,1.25)
 for t in getattr(ax,'_placed',[]):
  if grown.overlaps(t):return True
 for xs,ys in lines:
  pts=ax.transData.transform(list(zip(xs,ys)))
  for (x0,y0),(x1,y1) in zip(pts[:-1],pts[1:]):
   for f in [i/40 for i in range(41)]:
    if grown.contains(x0+(x1-x0)*f,y0+(y1-y0)*f):return True
 return False

def _clash(ax,box,lines):
 """[claude] 11-29: how badly a label box collides (for the case where every candidate collides): overlap area with
 placed labels (x100, a label over a label is the worst) + curve samples inside the box."""
 grown=box.expanded(1.06,1.25);score=0
 for t in getattr(ax,'_placed',[]):
  w=min(grown.x1,t.x1)-max(grown.x0,t.x0);h=min(grown.y1,t.y1)-max(grown.y0,t.y0)
  if w>0 and h>0:score+=100*w*h
 for xs,ys in lines:
  pts=ax.transData.transform(list(zip(xs,ys)))
  for (x0,y0),(x1,y1) in zip(pts[:-1],pts[1:]):
   score+=sum(grown.contains(x0+(x1-x0)*f,y0+(y1-y0)*f) for f in [i/40 for i in range(41)])
 return score

def label_extremes(ax,xs,ys,color,fmt,other=None,other_xs=None):
 """Print the lowest and the highest value of one curve at its point. Preferred side: away from the other curve
 (single curve: max above, min below); the rendered box is checked against labels, notes and both curves and the
 label moves to the other side (or beside the point) when it would collide. Edge points are anchored inward."""
 fig=ax.figure;renderer=fig.canvas.get_renderer()
 if not hasattr(ax,'_placed'):ax._placed=[t.get_window_extent(renderer) for t in ax.texts]
 lines=[(xs,ys)]+([(other_xs or xs,other)] if other is not None else [])
 lo=min(range(len(ys)),key=ys.__getitem__);hi=max(range(len(ys)),key=ys.__getitem__)
 bottom,top=ax.get_ylim();span=top-bottom
 for k,tag in ((hi,'max'),(lo,'min')):
  up=tag=='max' if other is None or other[k]==ys[k] else other[k]<ys[k]  # away from the other curve
  ha,dx='center',0
  if k==0:ha,dx='left',4
  elif k==len(ys)-1:ha,dx='right',-4
  candidates=[]
  for u in (up,not up):
   if not u and (ys[k]-bottom)/span<.2:candidates.append((('right',-8) if k==len(ys)-1 else ('left',8),-3,'top'))
   else:candidates.append(((ha,dx),10 if u else -11,'bottom' if u else 'top'))
  side=('right',-10) if k==len(ys)-1 else ('left',10)
  if k==len(ys)-1:candidates.insert(1,(('left',9),0,'center'))  # right of the last point, in the plot margin
  candidates+=[(side,0,'center'),((ha,dx),26 if up else -27,'bottom' if up else 'top')]
  candidates+=[((ha,dx),-27 if up else 26,'top' if up else 'bottom')]   # [claude] 11-29: far side too
  mk=lambda h,ddx,dy,va:ax.annotate(f'{tag} {fmt(ys[k])}',(xs[k],ys[k]),xytext=(ddx,dy),textcoords='offset points',
                 ha=h,va=va,color=color,fontsize=13,weight='bold',zorder=6,
                 bbox=dict(facecolor=BG,edgecolor='none',alpha=.75,pad=1))
  best=None
  for (h,ddx),dy,va in candidates:
   t=mk(h,ddx,dy,va);box=t.get_window_extent(renderer)
   if not _collides(ax,box,lines):best=None;break
   sc=_clash(ax,box,lines);t.remove()
   if best is None or sc<best[0]:best=(sc,(h,ddx,dy,va))
  if best is not None:   # [claude] 11-29: every candidate collides: keep the least-bad one (was: the last one, which put a min label over a max label)
   t=mk(*best[1]);box=t.get_window_extent(renderer)
  ax._placed.append(box)
