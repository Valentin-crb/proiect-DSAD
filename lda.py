import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f as fisher
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# Folderele in care salvam rezultatele si graficele
os.makedirs("data/lda", exist_ok=True)
os.makedirs("grafice/lda", exist_ok=True)

# Citim datele standardizate in date.py si inlocuim codul soiului cu numele lui
tabel = pd.read_csv("data/curate/date_standardizate.csv")
variabile = list(tabel)[:-1]
soiuri = ["Kama", "Rosa", "Canadian"]
x = tabel[variabile]
y = tabel["soi"].map({1: "Kama", 2: "Rosa", 3: "Canadian"})

# 1. Impartirea in set de antrenare (70%) si set de test (30%)
# stratify pastreaza aceleasi proportii ale soiurilor in ambele seturi
# random_state fixeaza impartirea, ca sa obtinem aceleasi rezultate la fiecare rulare
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, stratify=y, random_state=42)
print("Antrenare:", y_train.value_counts().to_dict())
print("Test:", y_test.value_counts().to_dict())

# 2. Puterea predictorilor, calculata doar pe setul de antrenare
# Mediile pe soiuri arata unde se afla fiecare soi fata de media generala, care este 0
medii = x_train.groupby(y_train).mean().loc[soiuri].T
print(medii.round(3))
medii.round(3).to_csv("data/lda/medii.csv", index_label="variabila")

# Matricele de imprastiere, ca la curs: SST = SSB + SSW
# SST este imprastierea totala, SSB cea dintre soiuri, SSW cea din interiorul soiurilor
n = len(x_train)
q = len(soiuri)
ng = y_train.value_counts().loc[soiuri].values
xg_med = medii.T.values - x_train.mean().values
sst = n * np.cov(x_train.values, rowvar=False, bias=True)
ssb = xg_med.T @ np.diag(ng) @ xg_med
ssw = sst - ssb

# Testul F compara imprastierea dintre soiuri cu cea din interiorul soiurilor
# Ipoteza nula: variabila are aceeasi medie la toate cele 3 soiuri
f_predictori = np.diag(ssb) / np.diag(ssw) * (n - q) / (q - 1)
putere = pd.DataFrame({"F": f_predictori, "p_value": fisher.sf(f_predictori, q - 1, n - q)},
                      index=variabile)
putere["semnificativ"] = putere["p_value"] < 0.05
putere = putere.sort_values("F", ascending=False)
print(putere)
putere.to_csv("data/lda/putere_predictori.csv", index_label="variabila")

# 3. Modelul LDA, construit doar pe setul de antrenare
# Numarul de axe este minimul dintre (numarul de soiuri - 1) si numarul de variabile
# Aici min(3 - 1, 7) = 2
# Probabilitatile apriorice sunt ponderile soiurilor, egale aici cu 1/3
# De aceea clasificarea liniara si cea bayesiana dau aceleasi rezultate
model = LinearDiscriminantAnalysis()
model.fit(x_train, y_train)
axe = ["Z1", "Z2"]

# Puterea de discriminare a axelor, ca la curs
# alpha sunt valorile proprii ale matricei SST^-1 * SSB, cate una pentru fiecare axa
# alpha este intre 0 si 1: cat din varianta axei vine din diferentele dintre soiuri
valori = np.linalg.eigvals(np.linalg.inv(sst) @ ssb)
alpha = np.array(sorted(valori.real, reverse=True)[:q - 1])
f_axe = alpha * (n - q) / ((1 - alpha) * (q - 1))
separare = pd.DataFrame({"alpha": alpha, "F": f_axe,
                         "p_value": fisher.sf(f_axe, q - 1, n - q),
                         "Procent": f_axe * 100 / f_axe.sum()}, index=axe)
separare["Procent cumulat"] = separare["Procent"].cumsum()
print(separare)
separare.to_csv("data/lda/putere_axe.csv", index_label="axa")

# Verificam ca rezultatul calculat cu numpy coincide cu cel din sklearn
print("Puterea axelor coincide cu sklearn:",
      np.allclose(separare["Procent"], model.explained_variance_ratio_ * 100))

# 4. Scorurile sunt coordonatele boabelor pe axele discriminante
z_train = pd.DataFrame(model.transform(x_train), index=x_train.index, columns=axe)
z_test = pd.DataFrame(model.transform(x_test), index=x_test.index, columns=axe)
centre = z_train.groupby(y_train).mean().loc[soiuri]
print(centre.round(3))
centre.round(3).to_csv("data/lda/centre.csv", index_label="soi")

# Corelatiile dintre variabile si axe ne spun ce inseamna fiecare axa
corelatii = pd.DataFrame(index=variabile)
for axa in axe:
    corelatii[axa] = x_train.corrwith(z_train[axa])
print(corelatii.round(3))
corelatii.round(3).to_csv("data/lda/corelatii.csv", index_label="variabila")

# Cercurile sunt boabele de antrenare, X-urile sunt boabele de test
# Patratele negre sunt centrele soiurilor
plt.figure(figsize=(9, 6))
plt.title("Boabele de grau pe axele discriminante")
sns.scatterplot(data=z_train, x="Z1", y="Z2", hue=y_train, hue_order=soiuri, alpha=0.5)
sns.scatterplot(data=z_test, x="Z1", y="Z2", hue=y_test, hue_order=soiuri,
                marker="X", s=70, legend=False)
plt.scatter(centre["Z1"], centre["Z2"], color="black", marker="s", s=80, label="Centre")
plt.legend(loc="lower right")
plt.savefig("grafice/lda/scoruri.png")
plt.close()

# 5. Distributiile soiurilor pe fiecare axa
# Cu cat curbele se suprapun mai putin, cu atat axa separa mai bine soiurile
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for i in range(2):
    sns.kdeplot(x=z_train[axe[i]], hue=y_train, hue_order=soiuri, fill=True, ax=ax[i])
    ax[i].set_title("Distributia soiurilor pe " + axe[i])
    ax[i].set_ylabel("Densitate")
plt.tight_layout()
plt.savefig("grafice/lda/distributii.png")
plt.close()

# 6. Evaluarea pe setul de test, adica pe boabe pe care modelul nu le-a vazut
predictie = model.predict(x_test)
print("Acuratete antrenare:", round(model.score(x_train, y_train), 4))

# Pe linii este soiul real, pe coloane este soiul prezis
matrice = pd.DataFrame(confusion_matrix(y_test, predictie, labels=soiuri),
                       index=soiuri, columns=soiuri)
print(matrice)

# Acuratetea pe soi: diagonala matricei impartita la numarul de boabe reale din soi
# Acuratetea globala: toate boabele clasificate corect, din toate boabele de test
corecte = np.diagonal(matrice)
acuratete_soi = corecte * 100 / matrice.sum(axis=1)
print("Acuratete globala:", round(corecte.sum() * 100 / len(y_test), 2))
print("Acuratete medie:", round(acuratete_soi.mean(), 2))

# Indexul Cohen-Kappa scade din acuratete potrivirile care ar aparea la intamplare
# Pe scala Landis si Koch, peste 0.8 inseamna o clasificare foarte buna
print("Index Cohen-Kappa:", round(cohen_kappa_score(y_test, predictie), 4))

tabel_confuzie = matrice.copy()
tabel_confuzie["Acuratete"] = acuratete_soi.round(2)
tabel_confuzie.to_csv("data/lda/matrice_confuzie.csv", index_label="real")

plt.figure(figsize=(7, 5))
plt.title("Matricea de confuzie pe setul de test")
sns.heatmap(matrice, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Soi prezis")
plt.ylabel("Soi real")
plt.tight_layout()
plt.savefig("grafice/lda/matrice_confuzie.png")
plt.close()

# Precizie: din boabele prezise ca fiind dintr-un soi, cate chiar sunt din el
# Recall: din boabele care sunt dintr-un soi, cate au fost gasite de model
raport = pd.DataFrame(classification_report(y_test, predictie, labels=soiuri,
                                            output_dict=True)).T.loc[soiuri]
raport = raport[["precision", "recall", "f1-score"]]
print(raport.round(3))
raport.round(3).to_csv("data/lda/raport_clasificare.csv", index_label="soi")

# Predictiile pe setul de test. "bob" este numarul randului din date_curate.csv, de la 0
predictii = pd.DataFrame({"soi_real": y_test, "soi_prezis": predictie})
predictii["corect"] = predictii["soi_real"] == predictii["soi_prezis"]
predictii = predictii.sort_index()
print(predictii[predictii["corect"] == False])
predictii.to_csv("data/lda/predictii_test.csv", index_label="bob")

# Un singur set de test are doar 63 de boabe, deci acuratetea depinde de impartire
# Validarea incrucisata imparte datele in 10 parti si testeaza pe rand pe fiecare
impartiri = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
acurateti = cross_val_score(LinearDiscriminantAnalysis(), x, y, cv=impartiri)
print("Acuratete medie, validare incrucisata:", round(acurateti.mean(), 4))
print("Minim si maxim:", round(acurateti.min(), 4), round(acurateti.max(), 4))

# 7. Comparatia cu ACP, pe toate boabele
# ACP cauta directiile cu varianta maxima, LDA cauta directiile care separa soiurile
scoruri_acp = pd.read_csv("data/acp/scoruri.csv")
z = pd.DataFrame(model.transform(x), columns=axe)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(data=scoruri_acp, x="c1", y="c2", hue="soi", hue_order=soiuri, ax=ax[0])
ax[0].set_title("ACP (fara soi)")
sns.scatterplot(data=z, x="Z1", y="Z2", hue=y, hue_order=soiuri, ax=ax[1])
ax[1].set_title("LDA (cu soi)")
plt.tight_layout()
plt.savefig("grafice/lda/comparatie_acp_lda.png")
plt.close()