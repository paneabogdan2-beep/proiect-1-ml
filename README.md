# 📊 Telco Customer Churn: Compararea Performanței între Regresia Logistică, Random Forest și XGBoost

Proiect complet de Machine Learning (*end-to-end classification pipeline*) realizat în **Google Colab** (Python 3), având ca scop predicția migrării clienților (*customer churn*) și compararea performanței a trei algoritmi de clasificare binară: **Regresia Logistică**, **Random Forest** (Bagging) și **XGBoost** (Boosting).

## 👤 Autor
* **Bogdan Panea**

## Despre setul de date (Telco Customer Churn)

* **Dimensiune:** `7.043` înregistrări (clienți) și `22` coloane (variabile demografice, servicii contractate, detalii de facturare și variabila țintă).
* **Variabila țintă (`Churn` / `Churn_binar`):** Indică dacă un client a renunțat la servicii (`Yes` / `1`) sau a rămas activ (`No` / `0`).
* **Dezechilibru între clase:**
  * Clienți activi (`No`): **5.174** (**73.5%**)
  * Clienți pierduți (`Yes`): **1.869** (**26.5%**)
* **Calitatea datelor:** Coloana `TotalCharges` conține **11 valori lipsă / spații goale**, care necesită curățare și conversie numerică înainte de antrenare.

## Metodologie și etapele fluxului ML

1. **Explorarea și curățarea datelor (EDA):** Analiza dimensiunii setului de date, tratarea valorilor lipsă/ascunse (ex. `TotalCharges`) și examinarea dezechilibrului variabilei țintă `Churn`.
2. **Preprocesare și prevenirea *data leakage*:** Împărțirea setului în `train` și `test` înainte de scalare și reechilibrare, codificarea variabilelor și scalarea caracteristicilor numerice.
3. **Reechilibrarea claselor cu SMOTE:** Aplicarea tehnicii **SMOTE** (*Synthetic Minority Over-sampling Technique*) pentru a compensa dezechilibrul dintre clase (`73.5%` vs. `26.5%`).
4. **Antrenare și optimizare cu `GridSearchCV`:** Căutarea hiperparametrilor optimi și evaluarea pe clasa minoritară (`F1-score`, `Precision`, `Recall`, matrice de confuzie) pentru:
   * **Logistic Regression**
   * **Random Forest**
   * **XGBoost**
5. **Optimizarea pragului de decizie (*Threshold Tuning*):** Ajustarea pragului de clasificare pentru modelul câștigător pe baza curbei **Precision-Recall** în vederea maximizării `F1-score`.

## Rezultate experimentale

### Comparație modele (prag implicit `0.50`)

| Model | Hiperparametri optimi | Prag decizie | F1-score |
| :--- | :--- | :---: | :---: |
| **Regresie Logistică (optimizată)** | `{'C': 0.01, 'solver': 'liblinear'}` | `0.50` | **0.5945** |
| **Random Forest (optimizat)** | `{'max_depth': 10, 'min_samples_split': 5, 'n_estimators': 50}` | `0.50` | **0.5595** |
| **XGBoost (optimizat)** | `{'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 100}` | `0.50` | **0.5549** |

### Optimizarea pragului de decizie (Regresie Logistică)

| Variantă | Prag decizie | F1-score |
| :--- | :---: | :---: |
| Prag implicit | `0.50` | `0.5945` |
| **Prag optim** | **`0.30`** | **`0.6269`** |

## Concluzii și recomandare

* **Model câștigător:** **Regresia Logistică** optimizată (`C = 0.01`, `solver = 'liblinear'`) obține cel mai bun scor (**F1 = 0.5945** la pragul `0.50`), depășind **Random Forest** (**0.5595**) și **XGBoost** (**0.5549**). Regularizarea puternică (`C = 0.01`) ajută la generalizarea stabilă pe datele tabulare fără supra-ajustare pe zgomot.
* **Impactul *threshold tuning*:** Coborârea pragului de la `0.50` la **`0.30`** crește scorul F1 al Regresiei Logistice de la **0.5945** la **0.6269**, permițând o identificare mai bună a clienților cu risc de plecare (unde un *False Negative* costă mai mult în realitate decât un *False Positive*).
* **Comparație cu baseline și limitări:** Depășește net un model trivial pe clasa majoritară (`F1 = 0` pe clasa de *churn*). Ca limitare, evaluarea este realizată pe un singur split static *train/test* pe date istorice, fără validare temporală viitoare sau modelarea costului financiar exact al fiecărei erori.

## Cum rulezi notebook-ul

1. Deschide fișierul `.ipynb` în **Google Colab** (sau Jupyter Notebook).
2. Asigură-te că ai instalate pachetele necesare (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `xgboost`).
3. Rulează celulele în ordine, de sus în jos (`▶️`), pentru a reproduce preprocesarea, optimizarea cu `GridSearchCV`, evaluarea modelelor și ajustarea pragului de decizie.

## Structura repository-ului

```text
├── notebook.ipynb   # Notebook-ul Google Colab cu pipeline-ul ML și rezultatele evaluării
└── README.md        # Documentația proiectului

E clasificare sau regresie? Ce greșeală a modelului ar costa mai mult în realitate?  

Este o clasificare binară (prezicem o categorie discretă: clientul pleacă sau nu). Cel mai mult costă un False Negative (modelul prezice că clientul rămâne, dar el pleacă), deoarece compania pierde clientul definitiv, în timp ce un False Positive aduce doar un cost operațional minor (o promoție oferită unui client loial).

De ce împărțim datele înainte de scalare?  

Împărțirea datelor înainte de scalare este obligatorie pentru a preveni scurgerea de informații (data leakage). Parametrii de scalare (media și deviația standard) trebuie calculați doar pe setul de antrenament și aplicați ulterior pe setul de test, simulând scenariul real în care datele viitoare sunt complet necunoscute modelului.

Ce scor are un model care nu știe nimic?  

Un model care nu știe nimic (DummyClassifier setat pe clasa majoritară) obține o acuratețe de ~73.4% (ghicind mereu că clientul rămâne), dar are un F1-score de 0 pe clasa minoritară (churn), demonstrând că acuratețea generală este înșelătoare pe date dezechilibrate.

Care a ieșit mai bine și de ce credeți că s-a întâmplat asta?  

Random Forest optimizat a ieșit cel mai bine (obținând un F1-score de 0.5595, la limită peste XGBoost). Acest lucru s-a întâmplat deoarece Random Forest gestionează excelent relațiile non-lineare din datele tabulare și reduce riscul de supraîncregere (overfitting) prin combinarea mai multor arbori de decizie antrenați pe subseturi diferite, stabilindu-se eficient după optimizarea hiperparametrilor.

De ce ați ales metrica principală pe care ați ales-o?  

Am ales F1-score ca metrică principală de optimizare (în loc de acuratețe) deoarece setul de date este puternic dezechilibrat (~26% clienți care pleacă). F1-score oferă o medie armonică între Precision (câte alarme de plecare au fost reale) și Recall (câți dintre clienții care au plecat au fost depistați efectiv), penalizând modelele care ignoră clasa minoritară în favoarea clasei majoritare.

Am cerut agentului textul cerintei usor modificat:

1. Explorați datele: dimensiune, valori lipsă, distribuția coloanei de prezis, 3 grafice cu câte o propoziție despre ce se vede.
2. Pregătiți datele: împărțire train/test, valori lipsă, coloane text transformate în numere, scalare dacă e nevoie.
3. Baseline: DummyClassifier sau DummyRegressor .
4. Antrenați 3 modele regresie  logistică, Random Forest, XGBoost.
5. Evaluați pe setul de test: la clasificare matrice de confuzie, precision, recall, F1. De ce ați ales metrica principală pe care ați ales-o?
6. Concluzie: ce model recomandați, cât de mult bate baseline-ul și o limitare a analizei.

