from pathlib import Path
import csv
import json
import sys
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from flowers.publication import cross_check
from flowers.common import CLASSES, read_rows
from flowers.classic import features_for_images

run = root / "results/h200-20261212-01"
data = root / "data/flower_photos"
paper = root / "paper"
cache = root / ".review"
cache.mkdir(exist_ok=True)
names = ["Majority", "LR / HSV", "SVM / HSV", "RF / HSV", "LR / Both", "SVM / Both", "RF / Both", "ResNet-18"]
species = ["Daisy", "Dandelion", "Rose", "Sunflower", "Tulip"]
summary = read_rows(run / "summary.csv")
manifest = read_rows(run / "manifest.csv")
dev, test = [[r for r in manifest if r["split"] == split] for split in ("development", "test")]
records = []
folders = []
for row in summary:
    name = row["experiment"]
    folder = run / ("resnet" if name == "resnet18" else "classic/" + name)
    folders.append(folder)
    index = {r["sample_id"]: r for r in read_rows(folder / "predictions.csv")}
    records.append([index[r["sample_id"]] for r in test])
truth = np.array([int(r["label_id"]) for r in test])
pred = np.array([[CLASSES.index(r["predicted_label"]) for r in rows] for rows in records])
trials = read_rows(run / "classic/cv_trials.csv")
grid = read_rows(run / "classic/cv_trial_summary.csv")
epochs = read_rows(run / "resnet/epochs.csv")
selected = int(json.loads(summary[-1]["selected_configuration"])["epochs"])
comparisons = [(4,1),(5,2),(6,3),(7,3)]
def values(key):
    return np.array([float(r[key]) for r in summary])

def cv_rows(i):
    if i == 7:
        return [r for r in epochs if r["stage"] != "refit" and int(r["epoch"]) == selected]
    return [r for r in trials if r["experiment"] == summary[i]["experiment"]
            and json.loads(r["parameters"]) == json.loads(summary[i]["selected_configuration"])]

def bootstrap():
    groups, inverse = np.unique([r["group"] for r in test], return_inverse=True)
    rng = np.random.default_rng(42)
    contributions = np.zeros((len(groups),8,5,5),dtype=np.float64)
    for i, p in enumerate(pred):
        np.add.at(contributions[:,i], (inverse,truth,p), 1)
    draws = []
    for _ in range(100):
        samples = rng.integers(len(groups), size=(100,len(groups)))
        weights = np.stack([np.bincount(s,minlength=len(groups)) for s in samples])
        cm = np.einsum("bg,gmij->bmij",weights,contributions,optimize=True)
        scores = (2*np.diagonal(cm,axis1=2,axis2=3)/(cm.sum(2)+cm.sum(3))).mean(2)
        for i in range(8):
            check = f1_score(truth,pred[i],sample_weight=weights[0,inverse],average="macro")
            np.testing.assert_allclose(check,scores[0,i])
        draws.append(scores)
    draws = np.vstack(draws)
    estimates = values("test_macro_f1")
    raw = list(draws.T) + [draws[:,a]-draws[:,b] for a,b in comparisons]
    labels = names + [names[a]+" minus "+names[b] for a,b in comparisons]
    points = list(estimates) + [estimates[a]-estimates[b] for a,b in comparisons]
    intervals = np.quantile(raw,[.025,.975],axis=1).T
    with (paper/"tables/intervals.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["comparison","estimate","lower","upper"])
        writer.writerows((label,point,*bounds) for label,point,bounds in zip(labels,points,intervals))
    print("Groups",len(groups),"paired cases",np.bincount(2*(pred[3]!=truth)+(pred[7]!=truth)))
    print(np.column_stack([points,intervals]).round(5))

if __name__ == "__main__":
    assert not cross_check(run)[1]
    assert len(trials)==95 and len(epochs)==87 and all(len(cv_rows(i))==5 for i in range(8))
    for i in range(8):
        for key in ("accuracy","macro_f1"):
            scores = [float(row["validation_"+key]) for row in cv_rows(i)]
            np.testing.assert_allclose([np.mean(scores),np.std(scores,ddof=1)],
                                       [values("cv_"+key+"_mean")[i],values("cv_"+key+"_sd")[i]])
    bootstrap()
    import torch
    from sklearn.decomposition import PCA
    matrices,_ = features_for_images(data,dev)
    features = [matrices["hsv"],matrices["hsv_hog"][:,48:],matrices["hsv_hog"],
                torch.load(run/"resnet/development_embeddings.pt",map_location="cpu",weights_only=True).numpy()]
    projected = []
    for matrix in features:
        pca = PCA(n_components=2,svd_solver="randomized",random_state=42)
        projected.append(pca.fit_transform(matrix))
        print("PC1 + PC2",pca.explained_variance_ratio_.sum())
    np.save(cache/"pca.npy",projected)
