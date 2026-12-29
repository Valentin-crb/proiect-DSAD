# proiect-DSAD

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
