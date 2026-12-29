import pandas as pd
import matplotlib.pyplot as plt

coloane = ["arie", "perimetru", "compactitate", "lungime",
           "latime", "asimetrie", "lungime_sant", "soi"]


date = pd.read_csv("./data/brute/seeds_dataset.txt", sep=r"\s+", header=None,
                   names=coloane)
# print(date.dtypes)
# print(date.isna().sum())
# print(date.duplicated().sum())
# print(date['soi'].value_counts())

coloane_fara_soi = ["arie", "perimetru", "compactitate", "lungime",
           "latime", "asimetrie", "lungime_sant"]
# for col in coloane_fara_soi:
#     plt.figure()
#     date.boxplot(column=col)
#     plt.title(col)
#     plt.show()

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
