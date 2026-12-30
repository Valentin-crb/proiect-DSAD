import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

os.makedirs("grafice/date", exist_ok=True)
os.makedirs("data/date", exist_ok=True)

coloane = ["arie", "perimetru", "compactitate", "lungime",
           "latime", "asimetrie", "lungime_sant", "soi"]


date = pd.read_csv("./data/brute/seeds_dataset.txt", sep=r"\s+", header=None,
                   names=coloane)
print(date.dtypes)
print(date.isna().sum())
print(date.duplicated().sum())
print(date['soi'].value_counts())

coloane_fara_soi = ["arie", "perimetru", "compactitate", "lungime",
           "latime", "asimetrie", "lungime_sant"]
# Statisticile descriptive ale variabilelor numerice
statistici = date[coloane_fara_soi].describe().T
statistici.round(3).to_csv("data/date/statistici.csv", index_label="variabila")

for col in coloane_fara_soi:
    plt.figure()
    date.boxplot(column=col)
    plt.title(col)
    plt.savefig("./grafice/date/boxplot_" + col + ".png")
    plt.close()

    plt.figure()
    date[col].hist(bins=10)
    plt.title(col)
    plt.xlabel(col)
    plt.ylabel("Numar de boabe")
    plt.savefig("./grafice/date/histograma_" + col + ".png")
    plt.close()

q1 = date["compactitate"].quantile(0.25)
q3 = date["compactitate"].quantile(0.75)
iqr = q3 - q1

extreme = date[(date["compactitate"] < q1 - 1.5 * iqr) |
               (date["compactitate"] > q3 + 1.5 * iqr)]
# print(extreme[["compactitate", "soi"]])

q1 = date["asimetrie"].quantile(0.25)
q3 = date["asimetrie"].quantile(0.75)
iqr = q3 - q1

extreme = date[(date["asimetrie"] < q1 - 1.5 * iqr) |
               (date["asimetrie"] > q3 + 1.5 * iqr)]
# print(extreme[["asimetrie", "soi"]])

date.to_csv("data/curate/date_curate.csv", index=False)

# Standardizam variabilele numerice, fara soi: medie 0 si abatere standard 1
x = date[coloane_fara_soi]
date_std = (x - x.mean()) / x.std(ddof=0)
print(date_std.mean().round(3))
print(date_std.std(ddof=0).round(3))

# Punem soiul la loc, nestandardizat, pentru ca este doar o eticheta
date_std["soi"] = date["soi"]
date_std.to_csv("data/curate/date_standardizate.csv", index=False)

# Matricea de corelatie arata ce variabile spun aproape acelasi lucru
corelatie = x.corr()
plt.figure(figsize=(9, 7))
plt.title("Corelatiile dintre variabile")
sns.heatmap(corelatie, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdYlBu")
plt.tight_layout()
plt.savefig("grafice/date/corelatie.png")
plt.close()

# Testul Bartlett: ipoteza nula spune ca variabilele nu sunt corelate
chi2, p = calculate_bartlett_sphericity(x)
print("Bartlett:", chi2, " p:", p)

# Indicele KMO arata cat de potrivite sunt datele pentru ACP
kmo_variabile, kmo_global = calculate_kmo(x)
print(pd.Series(kmo_variabile, index=coloane_fara_soi).round(3))
print("KMO global:", kmo_global)