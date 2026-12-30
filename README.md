# proiect-DSAD

Proiect la disciplina DSAD: analiza componentelor principale (ACP) și analiza discriminantă liniară (LDA), aplicate pe măsurători ale boabelor de grâu.

**Echipa:** Valentin Curbăt (datele), Cătălin Dobre (ACP), Alexandru Deselnicu (LDA)

## Cum se rulează

Din folderul proiectului, în ordinea aceasta, pentru că fiecare script folosește fișierele create de cel dinainte:

```
pip install -r requirements.txt
python date.py
python acp.py
python lda.py
```

## Datele

Am folosit setul **Seeds** din [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/236/seeds). Conține 210 boabe de grâu din 3 soiuri, câte 70 din fiecare: Kama, Rosa și Canadian. Pentru fiecare bob avem 7 măsurători.

Codul se află în `date.py`, datele în `data/brute` și `data/curate`, iar graficele în `grafice/date`.

| Variabilă | Ce înseamnă | Medie | Abatere standard | Minim | Maxim |
|---|---|---:|---:|---:|---:|
| arie | aria bobului | 14,848 | 2,910 | 10,590 | 21,180 |
| perimetru | perimetrul bobului | 14,559 | 1,306 | 12,410 | 17,250 |
| compactitate | cât de rotund este bobul (4π · arie / perimetru²) | 0,871 | 0,024 | 0,808 | 0,918 |
| lungime | lungimea bobului | 5,629 | 0,443 | 4,899 | 6,675 |
| latime | lățimea bobului | 3,259 | 0,378 | 2,630 | 4,033 |
| asimetrie | coeficientul de asimetrie | 3,700 | 1,504 | 0,765 | 8,456 |
| lungime_sant | lungimea șanțului de pe bob | 5,408 | 0,491 | 4,519 | 6,550 |

### Curățarea datelor

Fișierul original nu are nume de coloane și este separat prin taburi, uneori câte două la rând. Am ținut cont de asta la citire și am adăugat noi numele coloanelor. Nu am găsit valori lipsă sau rânduri duplicate.

<p align="center">
  <img src="grafice/date/boxplot_compactitate.png" width="400" alt="Boxplot pentru compactitate">
  <img src="grafice/date/boxplot_asimetrie.png" width="400" alt="Boxplot pentru asimetrie">
</p>

Cu regula 1,5 · IQR am găsit 5 valori extreme: 3 la compactitate și 2 la asimetrie. **Le-am păstrat**, din două motive:

- Sunt foarte aproape de limită, deci nu par greșeli de măsurare.
- Toate sunt din soiul Canadian, care are în general boabe mai puțin compacte și mai asimetrice. Dacă le ștergeam, pierdeam exact ce deosebește soiul de celelalte.

### Ce se vede în date

<p align="center">
  <img src="grafice/date/histograma_lungime_sant.png" width="500" alt="Histograma lungimii șanțului">
</p>

Histograma lungimii șanțului are două vârfuri, deși avem 3 soiuri. Kama și Canadian au șanțul de lungime apropiată și formează împreună vârful din stânga, iar Rosa îl are mai lung și formează vârful din dreapta.

<p align="center">
  <img src="grafice/date/corelatie.png" width="600" alt="Corelațiile dintre variabile">
</p>

Aria, perimetrul, lungimea, lățimea și lungimea șanțului sunt puternic corelate între ele (între 0,75 și 0,99), pentru că toate țin de mărimea bobului. Asimetria are legături slabe cu restul variabilelor.

### Standardizarea

Variabilele au scări foarte diferite: aria este în jur de 15, iar compactitatea în jur de 0,87. Le-am standardizat (medie 0, abatere standard 1), ca să conteze la fel în analiză. Soiul nu a fost standardizat, pentru că este doar o etichetă.

### Se potrivesc datele pentru ACP?

- **Testul Bartlett:** p < 0,001, deci respingem ipoteza că variabilele nu sunt corelate.
- **Indicele KMO global:** 0,788, adică un nivel bun.

| Variabilă | KMO |
|---|---:|
| lungime | 0,923 |
| latime | 0,873 |
| lungime_sant | 0,857 |
| arie | 0,757 |
| perimetru | 0,733 |
| compactitate | 0,582 |
| asimetrie | 0,538 |

Compactitatea și asimetria au valori mici, dar peste limita de 0,5. Le-am păstrat pentru că indicele global este bun și cu ele incluse și pentru că descriu forma bobului. Fără ele ar fi rămas doar variabile legate de mărime.

## Analiza componentelor principale (ACP)

Prin ACP am vrut să vedem dacă cele 7 măsurători ale boabelor de grâu pot fi rezumate prin mai puține dimensiuni. Am folosit datele standardizate, iar soiul nu a intrat în calcule. L-am folosit doar la final, pentru a colora graficul.

Codul se află în `acp.py`, tabelele în `data/acp`, iar graficele în `grafice/acp`.

### Câte componente păstrăm

| Componentă | Valoare proprie | Procent din varianță | Procent cumulat |
|---|---:|---:|---:|
| c1 | 5,031 | 71,87% | 71,87% |
| c2 | 1,198 | 17,11% | 88,98% |
| c3 | 0,678 | 9,69% | 98,67% |
| c4 | 0,068 | 0,98% | 99,65% |
| c5 | 0,019 | 0,27% | 99,91% |
| c6 | 0,005 | 0,08% | 99,99% |
| c7 | 0,001 | 0,01% | 100% |

<p align="center">
  <img src="grafice/acp/varianta.png" width="600" alt="Graficul valorilor proprii">
</p>

Criteriul Kaiser și pragul de 80% indică 2 componente, iar criteriul Cattell indică 3. Am păstrat **2 componente**, care rețin **88,98%** din varianță. A treia are valoarea proprie sub 1 și ar fi adăugat doar 9,69%.

### Ce înseamnă componentele

<p align="center">
  <img src="grafice/acp/corelograma.png" width="600" alt="Corelațiile dintre variabile și componente">
</p>

- **c1 reprezintă mărimea bobului.** Este puternic corelată cu aria (0,997), perimetrul (0,990), lățimea (0,971) și lungimea (0,950).
- **c2 reprezintă forma bobului.** Crește odată cu asimetria (0,785) și scade când bobul este mai compact (−0,579).

### Cum se așază soiurile

<p align="center">
  <img src="grafice/acp/scoruri.png" width="600" alt="Boabele de grâu pe primele două componente">
</p>

- **Rosa** are cele mai mari boabe și se află în dreapta graficului.
- **Canadian** are cele mai mici boabe, mai asimetrice și mai puțin compacte, și se află în stânga.
- **Kama** are boabe de mărime medie și se află între celelalte două.

Rosa și Canadian se separă complet pe c1. Kama se suprapune puțin cu ambele, mai ales cu Canadian.

### Cât de bună este reprezentarea

Primele două componente păstrează peste 95% din informația despre arie, perimetru, lungime și lățime. La compactitate (72%) și asimetrie (69%) se pierde mai mult, pentru că acestea sunt legate și de a treia componentă.

Conform cosinusurilor, 160 dintre cele 210 boabe sunt reprezentate în proporție de peste 80% pe primele două componente. Doar 17 boabe sunt sub 50%.

Am recalculat valorile proprii cu numpy și coincid cu cele obținute cu sklearn.

### Concluzii

- Cele 7 variabile pot fi înlocuite cu 2 componente, cu o pierdere de aproximativ 11% din varianță.
- Boabele diferă în primul rând prin mărime și abia apoi prin formă.
- Soiurile formează grupuri vizibile, deși ACP nu a ținut cont de ele. Măsurătorile conțin deci informație utilă pentru separarea lor prin LDA.

## Analiza discriminantă liniară (LDA)

Prin LDA am vrut să vedem cât de bine se pot recunoaște cele 3 soiuri din măsurători. Aici soiul intră în calcule. Am antrenat modelul pe 147 de boabe și l-am testat pe alte 63.

Codul se află în `lda.py`, tabelele în `data/lda`, iar graficele în `grafice/lda`.

### Ce separă soiurile

Toate cele 7 variabile diferă semnificativ între soiuri (testul F, p < 0,05). Cel mai bine separă perimetrul (F = 406,77) și aria (F = 401,90), iar cel mai slab asimetria (F = 38,16).

<p align="center">
  <img src="grafice/lda/scoruri.png" width="600" alt="Boabele de grâu pe axele discriminante">
</p>

- **Z1 (65,53% din separare)** reprezintă mărimea bobului și separă Rosa de Canadian.
- **Z2 (34,47% din separare)** ține mai mult de formă și separă Kama de celelalte două.

### Cât de bine clasifică modelul

<p align="center">
  <img src="grafice/lda/matrice_confuzie.png" width="500" alt="Matricea de confuzie">
</p>

Pe setul de test, modelul a clasificat corect 57 din 63 de boabe: acuratețe **90,48%**, index Cohen-Kappa **0,857**. Rosa este recunoscut în totalitate, iar 5 din cele 6 greșeli sunt între Kama și Canadian. Prin validare încrucișată, acuratețea medie este **96,19%**.

### ACP și LDA

<p align="center">
  <img src="grafice/lda/comparatie_acp_lda.png" width="800" alt="ACP și LDA alăturate">
</p>

ACP caută direcțiile cu varianță maximă, fără să știe soiurile. LDA caută direcțiile care le separă, de aceea grupurile se văd mai clar.

### Concluzii

- Soiurile se pot recunoaște din cele 7 măsurători, cu o acuratețe medie de aproximativ 96%.
- Mărimea bobului separă cel mai bine soiurile, dar pentru Kama contează și forma.
- Rosa se recunoaște cel mai ușor, iar confuziile apar mai ales între Kama și Canadian.
