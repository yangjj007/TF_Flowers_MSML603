"""Draw the same framework in native PowerPoint objects and Matplotlib."""
from figure_style import *
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.dml.color import RGBColor
from matplotlib.patches import FancyBboxPatch
from skimage.color import rgb2hsv

deck=Presentation()
deck.slide_width,deck.slide_height=Inches(14),Inches(5)
def page():
    global slide,fig,ax
    slide=deck.slides.add_slide(deck.slide_layouts[6])
    fig=plt.figure(figsize=(14,5))
    ax=fig.add_axes([0,0,1,1],xlim=(0,14),ylim=(5,0))
    ax.axis("off")
def box(x,y,w,h,text="",fill=None,c=ink,size=16,bold=False):
    dims=[Inches(v) for v in [x,y,w,h]]
    if fill:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.065",fc=fill,ec="none"))
        obj=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,*dims)
        obj.fill.solid()
        obj.fill.fore_color.rgb=RGBColor.from_string(fill[1:])
        obj.line.fill.background()
    else:
        obj=slide.shapes.add_textbox(*dims)
    if text:
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=size,color=c,weight="bold" if bold else "normal")
        frame=obj.text_frame
        frame.vertical_anchor=MSO_ANCHOR.MIDDLE
        frame.margin_left=frame.margin_right=frame.margin_top=frame.margin_bottom=0
        frame.word_wrap=False
        frame.text=text
        for para in frame.paragraphs:
            para.alignment=PP_ALIGN.CENTER
            para.font.name="Georgia"
            para.font.size=Pt(size)
            para.font.bold=bold
            para.font.color.rgb=RGBColor.from_string(c[1:])
def picture(i,x,y,w):
    path=cache/f"img{i}.png"
    ax.imshow(plt.imread(path),extent=(x,x+w,y+w,y),zorder=3,aspect="auto")
    slide.shapes.add_picture(str(path),Inches(x),Inches(y),Inches(w),Inches(w))
def bars(x,y,w,h):
    hsv=rgb2hsv(np.array(Image.open(cache/"img0.png").convert("RGB")))
    hist=np.histogram(hsv[:,:,0],bins=16,range=(0,1))[0]
    for j,val in enumerate(hist):
        height=max(.012,val/hist.max()*h)
        box(x+j*w/16,y+h-height,w/18,height,fill=blue)
page()
box(.03,.09,2.45,4.8,fill="#F0F3F6")
box(.1,.17,2.3,.48,"Shared split",size=17,bold=True)
picture(0,.49,.79,1.54)
box(.06,2.51,2.38,2.1,"3,666 images\n\n2,932 development\n734 held out",size=15)
for y,color,c,title in [(.09,"#EAF3FB",blue,"A    Handcrafted features"),(2.61,"#E7F4EF",green,"B    ImageNet transfer")]:
    box(2.94,y,8.08,2.28,fill=color)
    box(3.05,y+.08,4.12,.38,title,c=c,size=16,bold=True)
    for x in [2.48,5.51,8.1,11.02]:
        box(x,y+1,.46,.5,"→",c=c,size=23)
bars(3.13,.93,1.05,.77)
picture(2,4.48,.81,.99)
box(3.01,1.81,2.52,.4,"HSV       HOG",size=14)
box(6,.8,2.06,1.22,"48 bins\nor 1,812 values","#FFFFFF",blue,15)
box(8.63,.8,2.16,1.22,"Logistic / SVM\nRandom forest","#FFFFFF",ink,15)
box(3.15,3.28,2.34,1.22,"ResNet-18\nFrozen encoder","#FFFFFF",green,15)
box(6,3.28,2.06,1.22,"512 features\nper image","#FFFFFF",green,15)
box(8.63,3.28,2.16,1.22,"Linear head\n512 → 5","#FFFFFF",ink,15)
box(11.5,.09,2.47,4.8,fill="#FCF0E3")
box(11.5,.22,2.47,.5,"Evaluation",c=orange,bold=True)
box(11.5,.9,2.47,3.58,"Five folds\n↓\nSelect by\nmacro-F1\n↓\nRefit\n↓\nTest predictions",size=16)
fig.savefig(paper/"figures/F2.pdf")
fig.savefig(paper/"figures/F2.png",dpi=320)
plt.close(fig)
page()
for j,title in enumerate(["RGB input","Grayscale","Gradient cells","Hue histogram"]):
    x=.15+3.46*j
    box(x,.15,3.23,.67,title,fill="#EAF3FB",c=blue,bold=True)
    if j<3: picture(j,x+.15,1.1,2.92)
    else: bars(x+.12,1.1,3,2.92)
    box(x,4.17,3.23,.55,["128 × 128 pixels","Luminance","16 × 16 pixels per cell","16 hue bins"][j])
deck.save(root/"deliverables/Editable_Figures.pptx")
