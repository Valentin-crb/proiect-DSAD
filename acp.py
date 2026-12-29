import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# Folderele in care salvam rezultatele si graficele
os.makedirs("data/acp", exist_ok=True)
os.makedirs("grafice/acp", exist_ok=True)

# Citim datele deja standardizate in date.py si pastram variabilele numerice, fara soi
# Datele sunt standardizate ca toate variabilele sa conteze la fel, indiferent de unitatea de masura
tabel = pd.read_csv("data/curate/date_standardizate.csv")
variabile = list(tabel)[:-1]
x_std = tabel[variabile]
print("Shape:", x_std.shape)

# Verificam ca mediile sunt 0 si abaterile standard sunt 1
print("Medii:", x_std.mean().round(3).tolist())
print("Abateri standard:", x_std.std(ddof=0).round(3).tolist())

# Matricea de corelatie dintre variabile
R = x_std.corr()
print(R.round(3))

# Aplicam ACP pe datele standardizate
pca = PCA()
C = pca.fit_transform(x_std)
componente = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]

# Varianta totala este 7, cate 1 pentru fiecare variabila standardizata
# Inmultim procentul fiecarei componente cu 7 si obtinem valorile proprii
alpha = pca.explained_variance_ratio_ * 7
print("Valori proprii:", alpha.round(3))
print("Suma valorilor proprii:", alpha.sum().round(3))

# Vectorii proprii arata cat cantareste fiecare variabila in fiecare componenta
a = pd.DataFrame(pca.components_.T, index=variabile, columns=componente)
print(a.round(3))

# Componentele principale, adica noile coordonate ale fiecarui bob
C = pd.DataFrame(C, columns=componente)
print(C.head().round(3))

# Tabelul variantei arata cata informatie pastreaza fiecare componenta
varianta = pd.DataFrame({"Valoare proprie": alpha}, index=componente)
varianta["Procent"] = pca.explained_variance_ratio_ * 100
varianta["Procent cumulat"] = varianta["Procent"].cumsum()
varianta.index.name = "Componenta"
print(varianta.round(3))
varianta.round(3).to_csv("data/acp/varianta.csv")

# Kaiser pastreaza componentele cu valoarea proprie mai mare decat 1
k_kaiser = (alpha > 1).sum()

# Numaram componentele care nu ajung la 80% si o adaugam pe cea care trece pragul
k_procent = (varianta["Procent cumulat"] < 80).sum() + 1

# Cattell cauta cotul graficului
# Ne oprim prima data cand o scadere este mai mica decat scaderea care vine dupa ea
k_cattell = 7
for i in range(5):
    scadere = alpha[i] - alpha[i + 1]
    scadere_urmatoare = alpha[i + 1] - alpha[i + 2]
    if scadere < scadere_urmatoare:
        k_cattell = i + 2
        break

# Alegem cel mai mic numar dintre cele trei criterii
nr_componente = min(k_kaiser, k_procent, k_cattell)
print("Kaiser:", k_kaiser, " Procent 80%:", k_procent, " Cattell:", k_cattell)
print("Componente pastrate:", nr_componente)

# Graficul valorilor proprii, cu cate o linie pentru fiecare criteriu
plt.figure(figsize=(9, 6))
plt.title("Valorile proprii ale componentelor")
plt.xlabel("Componenta")
plt.ylabel("Valoare proprie")
plt.plot(componente, alpha, marker="o")
plt.axhline(1, color="green", label="Kaiser")
plt.axhline(alpha[k_procent - 1], color="magenta", label="Procent cumulat 80%")
plt.axhline(alpha[k_cattell - 1], color="cyan", label="Cattell")
plt.legend()
plt.savefig("grafice/acp/varianta.png")
plt.close()

# Corelatiile dintre variabile si componente ne spun ce inseamna fiecare componenta
# Valoarea proprie este varianta componentei, deci radicalul ei este abaterea standard
# Inmultim vectorii proprii cu abaterea standard si obtinem corelatiile
R_xc = a * np.sqrt(alpha)
print(R_xc.round(3))
R_xc.round(3).to_csv("data/acp/corelatii.csv")

plt.figure(figsize=(9, 6))
plt.title("Corelatiile dintre variabile si componente")
sns.heatmap(R_xc, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdYlBu")
plt.tight_layout()
plt.savefig("grafice/acp/corelograma.png")
plt.close()

# Scorurile sunt coordonatele boabelor pe componentele pastrate
# Soiul nu a fost folosit in ACP, il adaugam doar ca sa coloram graficul
scoruri = C[["c1", "c2"]].copy()
scoruri["soi"] = tabel["soi"].map({1: "Kama", 2: "Rosa", 3: "Canadian"})
print(scoruri.head())
scoruri.round(3).to_csv("data/acp/scoruri.csv", index=False)

plt.figure(figsize=(9, 6))
plt.title("Boabele de grau pe primele doua componente")
sns.scatterplot(data=scoruri, x="c1", y="c2", hue="soi")
plt.axhline(0, color="black", linewidth=0.5)
plt.axvline(0, color="black", linewidth=0.5)
plt.legend(loc="lower right")
plt.savefig("grafice/acp/scoruri.png")
plt.close()

# Comunalitatile arata cat din fiecare variabila pastram cu primele doua componente
# Ridicam corelatiile la patrat si le adunam, iar 1 inseamna ca am pastrat tot
comunalitati = R_xc[["c1", "c2"]] ** 2
comunalitati["comunalitate"] = comunalitati["c1"] + comunalitati["c2"]
print(comunalitati.round(3))
comunalitati.round(3).to_csv("data/acp/comunalitati.csv")

# Cosinusurile arata cat de bine este reprezentat fiecare bob pe componente
# Suma patratelor de pe un rand este toata informatia despre acel bob
# Impartim la ea ca sa aflam ce parte din informatie se vede pe fiecare componenta
C2 = C ** 2
cosinusuri = C2.div(C2.sum(axis=1), axis=0)[["c1", "c2"]]
cosinusuri["total"] = cosinusuri["c1"] + cosinusuri["c2"]
print(cosinusuri.head().round(3))
cosinusuri.round(3).to_csv("data/acp/cosinusuri.csv", index=False)

# Numaram cate boabe sunt bine reprezentate si cate sunt slab reprezentate
print("Boabe reprezentate peste 80%:", (cosinusuri["total"] > 0.8).sum())
print("Boabe reprezentate sub 50%:", (cosinusuri["total"] < 0.5).sum())

# Verificam rezultatul din sklearn, calculand valorile proprii si cu numpy
# Le ordonam descrescator, pentru ca numpy nu garanteaza ordinea lor
valori, vectori = np.linalg.eig(R)
valori = sorted(valori, reverse=True)

comparatie = pd.DataFrame({"sklearn": alpha, "numpy": valori}, index=componente)
print(comparatie.round(3))
comparatie.round(3).to_csv("data/acp/comparatie_sklearn_numpy.csv")
print("Valorile proprii coincid:", np.allclose(alpha, valori))

# Matricea R inmultita cu un vector propriu da acelasi vector inmultit cu valoarea lui proprie
print("Vectorii proprii sunt corecti:", np.allclose(R @ a, a * alpha))
