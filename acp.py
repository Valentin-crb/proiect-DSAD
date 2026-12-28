import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Folderele in care salvam rezultatele si graficele
os.makedirs("data/acp", exist_ok=True)
os.makedirs("grafice/acp", exist_ok=True)

# Citim datele curate si pastram doar variabilele numerice, fara soi
tabel = pd.read_csv("data/curate/date_curate.csv")
variabile = list(tabel)[:-1]
x = tabel[variabile]
print("Shape:", x.shape)

# Standardizam ca toate variabilele sa conteze la fel, indiferent de unitatea de masura
x_std = (x - x.mean()) / x.std(ddof=0)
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

# Alegem cel mai mic numar dintre cele trei criterii, ca la seminar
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
