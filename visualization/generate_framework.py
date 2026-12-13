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
deck.slide_width,deck.slide_height=Inches(14),Inches(6.25)
def page():
    global slide,fig,ax
    slide=deck.slides.add_slide(deck.slide_layouts[6])
    fig=plt.figure(figsize=(14,6.25))
    ax=fig.add_axes([0,0,1,1],xlim=(0,14),ylim=(6.25,0))
    ax.axis("off")
def box(x,y,w,h,text="",fill=None,c=ink,size=16,bold=False):
    dims=[Inches(v) for v in [x,y,w,h]]
    if fill:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="square,pad=0",fc=fill,ec="none"))
        obj=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,*dims)
        obj.fill.solid()
        obj.fill.fore_color.rgb=RGBColor.from_string(fill[1:])
        obj.line.fill.background()
        obj.shadow.inherit=False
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
            para.font.name="Arial"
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
from skimage.feature import hog
from skimage.color import rgb2gray
import torch
from torchvision.models import ResNet18_Weights
from flowers.resnet import load_backbone

plt.rcParams["font.family"]="DejaVu Sans"
blue,orange,ink="#1765A3","#BC501B","#192F45"
muted="#4D637B"
def tile(arr,x,y,w,h):
    path=cache/f"tile{len(slide.shapes)}.png"
    plt.imsave(path,arr)
    ax.imshow(arr,extent=(x,x+w,y+h,y),aspect="auto",zorder=3)
    slide.shapes.add_picture(str(path),Inches(x),Inches(y),Inches(w),Inches(h))
def rule(x,y,w,h=.018):
    box(x,y,w,h,fill="#D3DFEA")
def marker(x,y,c,diamond):
    ax.scatter(x,y,s=115,marker="D" if diamond else "o",facecolor=c if diamond else "white",
               edgecolor=c,linewidth=2,zorder=6)
    kind=MSO_SHAPE.DIAMOND if diamond else MSO_SHAPE.OVAL
    obj=slide.shapes.add_shape(kind,Inches(x-.078),Inches(y-.078),Inches(.156),Inches(.156))
    obj.fill.solid()
    obj.fill.fore_color.rgb=RGBColor.from_string(c[1:] if diamond else "FFFFFF")
    obj.line.color.rgb=RGBColor.from_string(c[1:])
    obj.line.width=Pt(1.7)

page()
rows=framework_rows()
rule(4.39,.12,.018,6)
rule(9.07,.12,.018,6)
box(.03,.06,4.22,.43,"Five flower categories",size=18,bold=True)
for j,name in enumerate(species):
    y=.68+j*.885
    box(.01,y,1.17,.75,name,size=13.5,bold=True)
    for k in range(4):
        image=ImageOps.fit(rgb(rows[4*j+k]["path"]),(220,220))
        tile(np.array(image),1.24+k*.765,y,.735,.735)
rule(.12,5.14,4.08)
box(.05,5.29,2.55,.37,"2,932 development",c=blue,bold=True,size=15)
box(2.59,5.29,1.61,.37,"734 test",c=orange,bold=True,size=15)
box(.12,5.75,4,.35,"Five group-aware folds",c=muted,size=14)
box(4.5,.06,4.48,.43,"Handcrafted features",size=18,bold=True)
torch.set_num_threads(3)
model=load_backbone(root/"assets/resnet18-f37072fd.pth",torch.device("cpu"))
transform=ResNet18_Weights.IMAGENET1K_V1.transforms()
for i,index in enumerate([1,8]):
    image=rgb(rows[index]["path"])
    arr=np.array(image.resize((128,128),Image.Resampling.BILINEAR))
    y=.64+i*1.02
    tile(arr,4.78,y,.96,.96)
    hsv=rgb2hsv(arr)
    for j,c in enumerate([blue,orange,"#795C9E"]):
        hist=np.histogram(hsv[:,:,j],bins=16,range=(0,1))[0]
        for k,v in enumerate(hist):
            height=max(.012,.27*v/max(hist))
            box(6.02+k*.089,y+.29+j*.31-height,.075,height,fill=c)
    _,edges=hog(rgb2gray(arr),orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),visualize=True)
    tile(plt.cm.Blues(np.clip(edges/np.percentile(edges,98),0,1)),7.76,y,.96,.96)
    with torch.inference_mode():
        z=transform(image)[None]
        z=model.maxpool(model.relu(model.bn1(model.conv1(z))))
        for k,layer in enumerate([model.layer1,model.layer2,model.layer3,model.layer4]):
            z=layer(z)
            a=z[0].mean(0).numpy()
            a=(a-a.min())/(np.ptp(a)+1e-9)
            tile(plt.cm.Blues(.06+.91*a),4.68+k*1.05,3.75+i*.92,.87,.87)
for x,label in [(5.26,"RGB"),(6.72,"HSV"),(8.24,"HOG")]:
    box(x-.54,2.67,1.08,.32,label,size=14,c=muted)
rule(4.58,3.08,4.3)
box(4.48,3.18,4.55,.42,"ResNet-18 activations",size=18,bold=True)
for j,n in enumerate([56,28,14,7]):
    box(4.61+1.05*j,5.56,1,.28,f"{n} × {n}",size=12,c=muted)
box(4.49,5.89,4.5,.3,"Frozen encoder   →   linear head",c=blue,bold=True,size=14)
box(9.19,.06,4.7,.43,"Test macro-F1",size=18,bold=True)
for x,label,c,diamond in [(9.72,"HSV",blue,False),(11.3,"HSV + HOG",orange,True)]:
    marker(x,.81,c,diamond)
    box(x+.09,.6,1.08 if not diamond else 1.95,.42,label,c=c,size=15,bold=True)
def xpos(v): return 10.92+2.71*v
for val in [0,.5,1]:
    x=xpos(val)
    box(x-.25,1.07,.5,.34,f"{val:g}",size=13,c=muted)
    rule(x,1.49,.012,3.57)
scores=values("test_macro_f1")
for j,label in enumerate(["Majority","Logistic","RBF SVM","Forest","ResNet-18"]):
    y=1.81+j*.89
    if j==4: box(9.21,y-.37,4.7,.75,fill="#EAF3FB")
    box(9.18,y-.23,1.58,.45,label,size=14,bold=j==4)
    rule(10.92,y,2.71)
    if j in (0,4):
        v=scores[0 if j==0 else 7]
        marker(xpos(v),y,ink,True)
        box(xpos(v)+(.16 if j==0 else -.95),y-.22,.8,.43,f"{v:.3f}",size=14,bold=True)
    else:
        a,b=scores[j],scores[j+3]

        for val,offset,c,d in [(a,-.14,blue,False),(b,.14,orange,True)]:
            marker(xpos(val),y+offset,c,d)
            box(xpos(val)+(-.93 if not d else .14),y+offset-.17,.78,.34,f"{val:.3f}",size=13,c=c)
box(9.2,5.98,4.7,.24,"Single scores for baseline and probe",size=12,c=muted)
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
