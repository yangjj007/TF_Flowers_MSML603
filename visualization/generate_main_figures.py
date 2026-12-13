from figure_style import *
from skimage.feature import hog
from skimage.color import rgb2gray,rgb2hsv

credits=[]
def note(key,row):
    credits.append((key,row.get("sample_id","excluded"),row["path"]))

def gallery(key,rows):
    fig,axes=canvas(rows,5,rows*.93+.23)
    for j,name in enumerate(species):
        candidates=[r for r in dev if int(r["label_id"])==j]
        for i in range(rows):
            row=candidates[[12,67,170,252,370][i]]
            photo(axes[i,j],row)
            note(key,row)
        axes[0,j].set_title(name)
    save(fig,key)

def compare(key,n):
    fig,axes=canvas(n,4,n*1.41)
    cases=2*(pred[3]!=truth)+(pred[7]!=truth)
    for i,case in enumerate([0,2,1,3]):
        ids=np.flatnonzero(cases==case)
        for j,k in enumerate(ids[np.linspace(0,len(ids)-1,n,dtype=int)]):
            ax=axes.flat[i*n+j]
            photo(ax,test[k])
            ax.set_title(test[k]["sample_id"]+"   "+species[truth[k]],fontsize=8,pad=2)
            for x,m,label in [(0,3,"RF"),(1,7,"RN")]:
                ax.text(x,-.04,label+" "+species[pred[m,k]],transform=ax.transAxes,ha="right" if x else "left",
                        va="top",fontsize=6.7,color=green if pred[m,k]==truth[k] else red)
            note(key,test[k])
    save(fig,key)

def confusion(ax,m,title,small=False):
    cm=confusion_matrix(truth,pred[m],normalize="true")*100
    ax.imshow(cm,vmin=0,vmax=100,cmap="Blues")
    for (i,j),val in np.ndenumerate(cm):
        ax.text(j,i,f"{val:.0f}",ha="center",va="center",color="white" if val>55 else ink,fontsize=6.6 if small else 7.5)
    for fn in (ax.set_xticks,ax.set_yticks):
        fn(range(5),["Da","Dn","Ro","Su","Tu"])
    ax.set_title(title,fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

def dynamics(ax,metric,title):
    style(ax,title)
    for prefix,color in [("train",blue),("validation",orange)]:
        a=np.array([float(r[prefix+"_"+metric]) for r in epochs if r["stage"]!="refit"]).reshape(5,15)
        mean,sd=a.mean(0),a.std(0,ddof=1)
        x=np.arange(1,16)
        ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.14)
        ax.plot(x,mean,color=color,label=prefix.title())
    ax.axvline(selected,color=ink,lw=.7,ls=":")
    ax.set_xticks([1,5,10,12,15])
    ax.set_xlabel("Epoch")
    ax.legend(loc="best",fontsize=6)

def sensitivity(ax,i,metric,title):
    style(ax,title)
    for offset,color,label,marker in [(0,blue,"HSV","o"),(3,orange,"Both","s")]:
        points=[r for r in grid if r["experiment"]==summary[i+offset]["experiment"]]
        ax.errorbar(range(3),[float(r[metric+"_mean"]) for r in points],
                    yerr=[float(r[metric+"_sd"]) for r in points],color=color,marker=marker,capsize=2,label=label)
    ax.set_xticks(range(3),["5","10","Full"] if i==3 else ["0.1","1","10"])
    ax.set_xlabel("Tree depth" if i==3 else "C")
    ax.margins(x=.18)

def parameter_plot():
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8,"axes.titleweight":"bold"}):
        fig,axes=plt.subplots(1,4,figsize=(7.25,2.67))
        fig.subplots_adjust(left=.056,right=.984,top=.73,bottom=.22,wspace=.38)
        for i,ax in enumerate(axes[:3],1):
            style(ax,["","Logistic regression","RBF SVM","Random forest"][i])
            for offset,c,label,mark in [(0,"#2375b6","HSV","o"),(3,"#c45118","HSV + HOG","s")]:
                rows=[r for r in grid if r["experiment"]==summary[i+offset]["experiment"]]
                means=np.array([float(r["macro_f1_mean"]) for r in rows])
                sd=np.array([float(r["macro_f1_sd"]) for r in rows])
                x=np.arange(3)
                for k,row in enumerate(rows):
                    scores=[float(r["validation_macro_f1"]) for r in trials if (r["experiment"],r["trial"])==(row["experiment"],row["trial"])]
                    assert len(scores)==5 and np.isclose(np.mean(scores),means[k])
                    ax.scatter(k+(.075 if offset else -.075)+np.linspace(-.045,.045,5),scores,s=6,marker=mark,color=c,alpha=.62,linewidths=0,zorder=3)
                ax.fill_between(x,means-sd,means+sd,color=c,alpha=.105,lw=0)
                ax.plot(x,means,color=c,ls="-" if offset else "--",lw=1.5 if offset else 1,
                        marker=mark,mfc=c if offset else "white",ms=4,label=label)
            ax.set_xticks(range(3),["5","10","Full"] if i==3 else ["0.1","1","10"])
            ax.set_xlabel("Max. depth" if i==3 else "Penalty C")
            ax.set_xlim(-.17,2.17)
            ax.locator_params(axis="y",nbins=5)
        ax=axes[3]
        style(ax,"Held-out test")
        for i in range(1,4):
            y=values("test_macro_f1")[[i,i+3]]
            ax.plot([0,1],y,color=["","#8064a4","#19897c","#3c5476"][i],marker=["","D","^","v"][i],
                    lw=1.2,ms=4,label=["","LR","SVM","RF"][i])
        ax.set_xticks([0,1],["HSV","Both"])
        ax.set_xlim(-.22,1.22)
        ax.set_xlabel("Features")
        ax.set_ylim(.415,.57)
        for a in axes:
            a.set_title(a.get_title(loc="left"),loc="left",fontsize=7.6)
            a.tick_params(colors="#495f78",pad=2)
        fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.02,1),
                   ncol=2,title="CV macro-F1    /    small marks: folds",title_fontsize=8)
        fig.legend(*ax.get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(1,1),
                   ncol=3,title="Test     /     macro-F1",title_fontsize=8,columnspacing=1.1)
        save(fig,"Sensitivity")

def learning_curves():
    rows={(int(r["fold"]),int(r["epoch"])):r for r in epochs if r["stage"]!="refit"}
    x=np.arange(1,16)
    assert len(rows)==75
    with plt.rc_context({"font.family":"DejaVu Sans","axes.titleweight":"bold"}):
        fig,axes=plt.subplots(1,4,figsize=(7.3,2.58))
        fig.subplots_adjust(left=.055,right=.985,top=.76,bottom=.20,wspace=.37)
        for j,(ax,title,key) in enumerate(zip(axes,["Cross-entropy","Accuracy (%)","Macro-F1","Accuracy gap (pp)"],["loss","accuracy","macro_f1","accuracy"])):
            style(ax,title)
            ax.set_title(title,loc="left",fontsize=8)
            ax.set_xticks([1,3,6,9,12,15])
            ax.set_xlabel("Epoch")
            ax.tick_params(colors="#495f78",pad=2)
            ax.axvline(selected,color=ink,lw=.9,ls=":",label="Selected epoch (12)")
            train,val=[np.array([[float(rows[f,t][k+"_"+key]) for t in x] for f in range(1,6)])*(100 if key=="accuracy" else 1) for k in ["train","validation"]]
            series=[(train,blue,"o","--","Training"),(val,"#c75019","s","-","Validation")]
            if j==3:
                series=[(train-val,green,"D","-","Training minus validation")]
                ax.axhline(0,color="#8995a1",lw=.6)
            for a,c,m,ls,label in series:
                y,sd=a.mean(0),a.std(0,ddof=1)
                print(label,key,y[[0,11,14]])
                ax.fill_between(x,y-sd,y+sd,color=c,alpha=.13,lw=0)
                ax.plot(x,y,ls=ls,color=c,marker=m,ms=3,mew=.75,mfc="white" if ls=="--" else c,label=label)
        h=axes[0].get_lines()
        fig.legend(handles=[h[1],h[2],axes[3].get_lines()[-1],h[0]],ncol=4,loc="upper center",fontsize=8)
        save(fig,"F3")

def main_plots():
    gallery("F1",2)
    parameter_plot()
    learning_curves()
    fig,axes=canvas(1,3,2.15)
    dynamics(axes[0,0],"macro_f1","(a) Probe macro-F1")
    confusion(axes[0,1],3,"(b) RF / HSV")
    confusion(axes[0,2],7,"(c) ResNet-18")
    save(fig,"F4")
    compare("F5",2)

def image_plots():
    gallery("S1",5)
    exclusions=read_rows(run/"excluded.csv")
    pairs=read_rows(run/"near_duplicates.csv")
    fig,axes=canvas(2,4,2.55)
    for j,pair in enumerate([[exclusions[2]["path"],exclusions[2]["duplicate_of"]],
                             [r["path"] for r in exclusions[:2]]]+[[r["left"],r["right"]] for r in [pairs[0],pairs[-1]]]):
        for i,path in enumerate(pair):
            photo(axes[i,j],{"path":path})
            note("S2",{"path":path})
        axes[0,j].set_title(["Exact copy","Two labels","Hash distance 0","Distance "+pairs[-1]["distance"]][j])
    save(fig,"S2")
    fig,axes=canvas(2,4,2.65)
    for i,row in enumerate([dev[12],dev[-35]]):
        note("S4",row)
        im=np.asarray(rgb(row["path"]).resize((128,128),Image.Resampling.BILINEAR))
        gray=rgb2gray(im)
        _,h=hog(gray,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),visualize=True)
        for j,a in enumerate([im,gray,h]):
            axes[i,j].imshow(a,cmap="gray")
            axes[i,j].axis("off")
        for j,color in enumerate(palette[:3]):
            bins=np.histogram(rgb2hsv(im)[:,:,j],range=(0,1),bins=16)[0]
            axes[i,3].plot(range(16),bins/bins.sum(),color=color,label="HSV"[j])
        axes[i,3].set_xticks([0,5,10,15])
        if i==0: axes[i,3].legend()
        if i==0:
            for j,arr in enumerate([im,gray,h]):
                plt.imsave(cache/f"img{j}.png",arr,cmap="gray")
    for ax,label in zip(axes[0],["RGB input","Luminance","HOG cells","HSV bin mass"]):
        ax.set_title(label)
    save(fig,"S4")
    compare("S14",4)
    fig,axes=canvas(3,4,4.1)
    errors=np.flatnonzero(pred[7]!=truth)
    for ax,k in zip(axes.flat,errors[np.linspace(0,len(errors)-1,12,dtype=int)]):
        photo(ax,test[k])
        ax.set_title(f'{test[k]["sample_id"]}  {species[truth[k]]} → {species[pred[7,k]]}',fontsize=7,pad=3)
        note("S15",test[k])
    save(fig,"S15")
    lines=(data/"LICENSE.txt").read_text(encoding="utf8").splitlines()
    lookup={line.split()[0]:line for line in lines if ".jpg " in line}
    for row in framework_rows():
        note("F2",row)
    with (paper/"Credits.txt").open("w",encoding="utf8") as out:
        print("TF Flowers photographs, CC BY 2.0 https://creativecommons.org/licenses/by/2.0/\nImages resized, cropped or converted to feature views. Figure order is recorded below.",file=out)
        for key,idx,path in credits:
            print(key,idx,lookup[path],file=out)

if __name__=="__main__":
    main_plots()
    image_plots()

