from statistical_analysis import *

def table(key,header,rows):
    columns=header.split("|")
    with (paper/"tables"/(key+".tex")).open("w",encoding="utf-8") as out:
        print(r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"+"r"*(len(columns)-1)+r"@{}}\toprule",file=out)
        print(" & ".join(columns)+r"\\\midrule",file=out)
        for row in rows:
            assert len(row)==len(columns)
            print(" & ".join(map(str,row))+r"\\",file=out)
        print(r"\bottomrule\end{tabular*}",file=out)

stats=json.loads((run/"dataset.json").read_text())
counts=[[stats["raw_counts"][k],stats["clean_counts"][k],stats["split_counts"]["development"][k],
         stats["split_counts"]["test"][k]] for k in CLASSES]
table("S1","Class|Raw|Retained|Development|Test",[[s,*c] for s,c in zip(species,counts)]+[["Total",*np.sum(counts,axis=0)]])
table("T1","Partition|"+"|".join(species)+"|Total",[[name,*c,sum(c)] for name,c in zip(["Original","Development","Test"],np.array(counts).T[[0,2,3]])])
table("S2","Validation fold|"+"|".join(species)+"|Total",[[i,*[counts[k] for k in CLASSES],sum(counts.values())] for i,counts in stats["fold_counts"].items()])
table("S3","Descriptor|Input|Spatial support|Dimension",[
    ["HSV","RGB to HSV","Global, 16 bins per channel",48],["HOG","Gray","7 by 7 overlapping blocks","1,764"],
    ["Both","RGB","Concatenation","1,812"],["ResNet-18","RGB","Global average pooling",512]])
table("S4","Model|Search|Fixed settings",[
    ["Majority","None","Most frequent class"],["Logistic",r"$C\in\{0.1,1,10\}$","L2, 2,000 iterations max."],
    ["SVM",r"$C\in\{0.1,1,10\}$",r"RBF, $\gamma$ set by scale"],
    ["Forest","5, 10, unlimited","200 trees, leaf minimum 1"],["Linear head","Epochs 1 to 15","AdamW, batch 64"]])
table("S5","Model|HSV|HSV + HOG|Rule",[
    ["Logistic","10","0.1","Inverse penalty strength"],["SVM","10","10","Margin penalty"],
    ["Forest","Unlimited","10","Maximum depth"],["Probe","---","---","Epoch 12 of 15"]])
env=stats["environment"]
table("S6","Component|Version or setting",[
    ["Runtime","Linux, Python "+env["python"]],["CPU","Four requested threads per estimator or pool"],
    ["GPU","NVIDIA H200, CUDA 12.9"],["PyTorch / torchvision","2.8.0a0 / 0.22.0a0 (NVIDIA builds)"],
    ["NumPy / SciPy","1.26.4 / 1.15.3"],["scikit-learn / scikit-image","1.6.1 / 0.25.2"],["Pillow / TensorBoard","11.2.1 / 2.16.2"]])
def pm(mean,sd):
    return f"{100*mean:.2f}"+r"$\pm$"+f"{100*sd:.2f}"
main=[]
full=[]
cost=[]
for i,name in enumerate(names):
    r=summary[i]
    val=[pm(float(r["cv_"+m+"_mean"]),float(r["cv_"+m+"_sd"])) for m in ["accuracy","macro_f1"]]
    hold=[f"{100*float(r['test_'+m]):.2f}" for m in ["accuracy","macro_f1"]]
    if i in [3,7]: hold=[r"\textbf{"+s+"}" for s in hold]
    main.append([name,*val,*hold])
    train=[float(row["train_accuracy"]) for row in cv_rows(i)]
    full.append([name,pm(np.mean(train),np.std(train,ddof=1)),*val,*hold])
    d,t,f,p=[float(r[k]) for k in ["development_feature_seconds","test_feature_seconds","fit_seconds","predict_seconds"]]
    cost.append([name,f"{d:.2f}",f"{t:.2f}",f"{f:.4f}",f"{p*1000:.2f}",f"{p*1e6/734:.2f}"])
# Set means and fold dispersion in separate, aligned typographic layers.
citations=["sklearn","cox","svm","rf","cox","svm","rf","res"]
with (paper/"tables/T2.tex").open("w",encoding="utf8") as out:
    print(r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}cccccc@{}}\toprule",file=out)
    print(r"Method & Features & \multicolumn{2}{c}{Five-fold validation} & \multicolumn{2}{c}{Independent test}\\",file=out)
    print(r"\cmidrule(lr){3-4}\cmidrule(lr){5-6} & & Accuracy & Macro-F1 & Accuracy & Macro-F1\\\midrule",file=out)
    for i in [0,1,4,2,5,3,6,7]:
        if i in [1,7]: print(r"\midrule",file=out)
        if i in [2,3]: print(r"\addlinespace[3pt]",file=out)
        method=names[i].split(" / ")[0]
        feature="---" if i==0 else ("ImageNet" if i==7 else ("HSV" if i<4 else "HSV + HOG"))
        label=method+r" {\scriptsize\citep{"+citations[i]+"}}"
        cv=[]
        for field in main[i][1:3]:
            mean,sd=field.split(r"$\pm$")
            cv.append(mean+r"\,{\scriptsize\color{black!65}("+sd+")}")
        print(" & ".join([label,feature,*cv,*main[i][3:]])+r"\\",file=out)
    print(r"\bottomrule\end{tabular*}",file=out)
table("S7","Method|Train Acc.|CV Acc.|CV F1|Test Acc.|Test F1",full)
table("T3","Method|Dev. features (s)|Refit (s)|Predict (ms)",[[a,b,d,e] for a,b,c,d,e,f in cost])
table("S9",r"Method|Dev. (s)|Test (s)|Fit (s)|Pred. (ms)|$\mu$s/image",cost)
table("S8","Estimate|Point|2.5th percentile|97.5th percentile",[[r["comparison"],*[f"{float(r[k]):.4f}" for k in ["estimate","lower","upper"]]] for r in read_rows(paper/"tables/intervals.csv")])
table("S10","Method|"+"|".join(species),[[names[i],*["/".join(f"{100*float(r[k]):.0f}" for k in ["precision","recall","f1"]) for r in read_rows(folder/"test_per_class.csv")]] for i,folder in enumerate(folders)])
