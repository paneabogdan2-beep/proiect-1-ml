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
* **Probleme de calitate a datelor identificate:** Coloana `TotalCharges` conține **11 valori lipsă / spații goale**, care necesită curățare și conversie numerică în etapa de preprocesare.

## Metodologie și etapele fluxului ML

1. **Explorarea și curățarea datelor (EDA):** Analiza dimensiunii setului de date, verificarea valorilor lipsă/ascunse (ex. `TotalCharges`) și examinarea distribuției dezechilibrate a variabilei țintă `Churn`.
2. **Preprocesare și Feature Engineering:** Codificarea variabilelor categorice, gestionarea valorilor lipsă și scalarea caracteristicilor numerice pentru modelele sensibile la scară (în special Regresia Logistică).
3. **Reechilibrarea claselor cu SMOTE:** Aplicarea tehnicii **SMOTE** (*Synthetic Minority Over-sampling Technique*) pentru a trata dezechilibrul dintre clase (`73.5%` vs. `26.5%`) și a îmbunătăți detecția clienților cu risc de plecare.
4. **Antrenare și optimizare cu `GridSearchCV`:** Antrenarea și reglarea hiperparametrilor pentru:
   * **Logistic Regression** (model liniar de referință)
   * **Random Forest** (ansamblu bazat pe *Bagging*)
   * **XGBoost** (ansamblu bazat pe *Gradient Boosting*)
5. **Threshold Tuning & Evaluare:** Ajustarea pragului de decizie (*threshold tuning*) pe baza curbei **Precision-Recall** și evaluarea riguroasă orientată spre clasa minoritară folosind **F1-score**, **Precision**, **Recall** și **matrici de confuzie**.

## Cum rulezi notebook-ul

1. Deschide fișierul `.ipynb` în **Google Colab** (sau Jupyter Notebook).
2. Asigură-te că ai instalate bibliotecile necesare (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `xgboost`).
3. Rulează celulele în ordine, de sus în jos (`▶️`), pentru a parcurge explorarea datelor, preprocesarea cu SMOTE, optimizarea prin `GridSearchCV` și evaluarea finală a modelelor.

## Structura repository-ului
```text
├── notebook.ipynb   # Notebook-ul Google Colab cu întregul pipeline ML și rezultatele evaluării
└── README.md        # Documentația proiectului

```text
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

