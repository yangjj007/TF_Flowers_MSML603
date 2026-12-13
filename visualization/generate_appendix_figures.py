from generate_main_figures import *

fig,axes=canvas(1,1,1.65)
ax=axes.item()
for i in range(5):
    for j in range(6):
        color,label=("#e1ebf4","Fit") if j!=i else ("#ffd9af","Validate")
        if j==5: color,label="#d8eae3","Locked test"
        ax.barh(i,.98,left=j,color=color,height=.9)
        ax.text(j+.49,i,label,ha="center",va="center",fontsize=7)
ax.set_yticks(range(5),[f"Run {i+1}" for i in range(5)])
ax.set_xticks(np.arange(6)+.49,["586","589","586","586","585","734 images"])
ax.invert_yaxis()
ax.margins(0)
save(fig,"S3")
fig,axes=canvas(2,2,3.85)
labels=np.array([int(r["label_id"]) for r in dev])
for ax,z,title in zip(axes.flat,np.load(cache/"pca.npy"),["HSV","HOG","HSV + HOG","ResNet-18"]):
    for i in range(5):
        ax.scatter(*z[labels==i].T,c=palette[i],s=2,alpha=.48,linewidth=0,label=species[i])
    ax.set_title(title,loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
axes[0,0].legend(loc="upper left",fontsize=6,markerscale=3)
save(fig,"S5")
fig,axes=canvas(1,3,1.9)
for i,ax in enumerate(axes.flat,1):
    sensitivity(ax,i,"accuracy",["","LR","SVM","RF"][i])
axes[0,0].legend(fontsize=6)
save(fig,"S6")
fig,axes=canvas(1,1,2)
ax=axes.item()
for i in range(8):
    y=[float(r["validation_macro_f1"]) for r in cv_rows(i)]
    ax.scatter(i+np.linspace(-.15,.15,5),y,color=blue,s=10)
    ax.plot([i-.23,i+.23],[np.mean(y)]*2,color=orange)
ax.set_xticks(range(8),names,fontsize=6)
ax.set_ylabel("Validation macro-F1")
save(fig,"S7")
fig,axes=canvas(1,1,1.6)
ax=axes.item()
ax.axvline(0,c=ink,lw=.7,ls=":")
for j,r in enumerate(read_rows(paper/"tables/intervals.csv")[8:]):
    ax.plot([float(r["lower"]),float(r["upper"])],[j,j],lw=2,c=blue)
    ax.plot(float(r["estimate"]),j,"o",c=orange)
ax.set_yticks(range(4),["LR + HOG","SVM + HOG","RF + HOG","Probe vs. RF / HSV"])
ax.set_ylim(-.5,3.5)
ax.set_xlabel("Difference in test macro-F1")
save(fig,"S8")
fig,axes=canvas(1,3,2.1)
for ax,key,label in zip(axes.flat,["loss","accuracy","macro_f1"],["Cross-entropy","Accuracy","Macro-F1"]):
    dynamics(ax,key,label)
save(fig,"S9")
fig,axes=canvas(1,3,2.25)
for ax,key,title,c in zip(axes.flat,["development_feature_seconds","fit_seconds","predict_seconds"],
                            ["Development features","Final fit","Test prediction"],palette):
    ax.barh(range(8),values(key),color=c,height=.6)
    ax.set_yticks(range(8),names if ax==axes[0,0] else [])
    ax.set_title(title)
    ax.set_xlabel("Seconds")
    ax.invert_yaxis()
    if key!="development_feature_seconds": ax.set_xscale("log")
save(fig,"S10")
fig,axes=canvas(1,1,2.5)
ax=axes.item()
for i,(x,y) in enumerate(zip((values("test_feature_seconds")+values("predict_seconds"))*1000/len(test),values("test_macro_f1"))):
    ax.plot(x,y,"o",c=green if i==7 else blue)
    ax.annotate(names[i],(x,y),xytext=[(5,3),(-55,-5),(-54,0),(-44,9),(3,-8),(0,7),(4,0),(6,-3)][i],textcoords="offset points",fontsize=7)
ax.set(xlim=(-.3,12.4),ylim=(0,1),xlabel="Feature extraction and prediction (ms per test image)",ylabel="Test macro-F1")
save(fig,"S11")
fig,axes=canvas(2,4,3.8)
for i,ax in enumerate(axes.flat): confusion(ax,i,names[i],True)
save(fig,"S12")
fig,axes=canvas(1,1,2.65)
ax=axes.item()
scores=np.array([[float(r["f1"]) for r in read_rows(folder/"test_per_class.csv")] for folder in folders])
ax.imshow(scores,cmap="Blues",aspect="auto",vmin=0,vmax=1)
for (i,j),v in np.ndenumerate(scores):
    ax.text(j,i,f"{v:.3f}",va="center",ha="center",color="white" if v>.55 else ink)
ax.set_yticks(range(8),names)
ax.set_xticks(range(5),species)
save(fig,"S13")
