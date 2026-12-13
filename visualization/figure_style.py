import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from statistical_analysis import *

blue,orange,green,red,ink = "#2868a0","#ce711f","#177b66","#b34048","#233347"
palette = [blue,orange,"#9971af",green,red]
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":8,"axes.titlesize":9,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,"axes.labelcolor":ink,
    "axes.titlecolor":ink,"axes.edgecolor":"#8995a1","xtick.labelsize":7,"ytick.labelsize":7,
    "lines.linewidth":1.35,"lines.markersize":4,"legend.frameon":False,"legend.fontsize":7,
    "pdf.fonttype":42,"savefig.dpi":320,"xtick.major.size":2,"ytick.major.size":2})
def canvas(rows,cols,height):
    return plt.subplots(rows,cols,figsize=(7.1,height),layout="constrained",squeeze=False)
def save(fig,key):
    base=paper/"figures"
    if key.startswith("S"):
        base=base/"appendix"
    for suffix in ["pdf","png"]:
        fig.savefig(base/f"{key}.{suffix}",bbox_inches="tight",pad_inches=.03)
    plt.close(fig)
def rgb(path):
    with Image.open(data/path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")
def photo(ax,row):
    ax.imshow(ImageOps.fit(rgb(row["path"]),(500,300)))
    ax.set_axis_off()
def style(ax,title):
    ax.set_title(title,loc="left",pad=5)
    ax.grid(axis="y",color="#dce1e7",lw=.55)
    ax.set_axisbelow(True)

def framework_rows():
    return [row for j in range(5) for row in [[r for r in dev if int(r['label_id'])==j][k] for k in (12,67,170,252)]]
