# ALS detection from voice recordings (Naive Bayes, SVM, ANN and weighted soft voting)

Course project for *Adquisición y manejo de señales* (Biomedical Engineering, Universidad Autónoma de Chihuahua). Presented at the Feria de Proyectos, Winter 2026.

We detect patients with **ALS with speech impairment** from their voice, using six interpretable acoustic features and four classifiers implemented from scratch in GNU Octave:

- **Naive Bayes** (Gaussian)
- **Support Vector Machine** (3-pivot method, with Platt scaling to get probabilities)
- **Artificial Neural Network** (6 inputs, 5 hidden neurons with tanh, 2 softmax outputs; learning rate 0.001, L2 = 0.01, 400 epochs)
- **Weighted soft voting** that combines the three, with weights based on each model's training F1 (Bayes 0.329, SVM 0.329, ANN 0.342)

An Octave GUI (`interfaz_ELA.m`) shows each model's ALS probability for a participant and the final voting decision.

## Results

Test set (n = 30: 14 ALS, 16 healthy), metrics in %:

| Model | Precision | Accuracy | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | **85.7** | **86.7** | **85.7** | **85.7** |
| SVM | 84.6 | 83.3 | 78.6 | 81.5 |
| ANN | 80.0 | 83.3 | **85.7** | 82.8 |
| Weighted soft voting | **85.7** | **86.7** | **85.7** | **85.7** |

Training set (n = 70: 35 ALS, 35 healthy):

| Model | Precision | Accuracy | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 81.8 | 80.0 | 77.1 | 79.4 |
| SVM | 89.3 | 81.4 | 71.4 | 79.4 |
| ANN | 84.8 | 82.9 | **80.0** | **82.4** |
| Weighted soft voting | **89.7** | 82.9 | 74.3 | 81.2 |

All four models reach an F1 above 80% on the test set. Most errors come from patients with mild speech impairment and from healthy controls with voice alterations.

## Data

We used **VOC-ALS** (Dubbioso et al., *Scientific Data*, 2024, [doi:10.1038/s41597-024-03597-2](https://doi.org/10.1038/s41597-024-03597-2)): 1,224 smartphone voice recordings from 153 Italian-speaking participants.

- We selected 100 participants: all 51 healthy controls and the 49 ALS patients with speech impairment (ALSFRS-R speech subscore ≤ 3). This uses 800 of the 1,224 recordings.
- Random split: 70 for training, 30 for testing (the test IDs are listed in `extraer_caracteristicas.m`).
- Normalization values are computed on the training set only.

The recordings and the original spreadsheet are **not included** in this repository. Download them from the dataset's official source.

## Features

One vector per participant, built from 8 tasks (sustained vowels a, e, i, o, u and fast repetition of pa, ta, ka):

| Feature | What it captures |
|---|---|
| ln(SD of F0, vowels) | Pitch stability while holding a vowel |
| ln(SD of F0, syllables) | Pitch control while moving tongue and lips |
| ln(jitter, vowels) | Cycle-to-cycle irregularity of vocal fold vibration |
| HNR, vowels (dB) | Breathy or hoarse voice |
| Vowel duration (s) | Breath control |
| Syllable irregularity | Coordination of tongue and lips (coefficient of variation of inter-syllable intervals) |

The first four come from the measures included in VOC-ALS. Vowel duration and syllable irregularity were computed with our own Octave code from the `.wav` files.

## Files

| File | What it does |
|---|---|
| `extraer_caracteristicas.m` | Reads VOC-ALS and builds `caracteristicas_ELA.csv` |
| `bayes_vocales.m` | Trains and evaluates Naive Bayes (with GUI) |
| `svm_ela.m` | Trains the SVM and saves `coeficientes_svm.csv` |
| `Entrenamiento_ANN_ELA.m` | Trains the neural network |
| `Prueba_ANN_ELA.m` | Tests the trained network on one participant |
| `interfaz_ELA.m` | GUI comparing all models and the weighted vote |
| `red_ELA8282.mat`, `red_ELA.mat` | Trained network weights |
| `coeficientes_svm.csv` | Trained SVM coefficients |

## How to run

1. Install [GNU Octave](https://octave.org) and the `io` package (`pkg install -forge io`).
2. Put the VOC-ALS recordings and `VOC-ALS.xlsx` in a folder called `vocales/`.
3. Run `extraer_caracteristicas` to create `caracteristicas_ELA.csv`.
4. Run `interfaz_ELA` to compare the models.

## Limitations

- Small test set (30 participants): each correct prediction is worth 3.3 accuracy points, so results are preliminary.
- No cross-validation.
- Italian-speaking participants only; performance on Spanish speech was not evaluated.
- No clinical validation. This is a student project, not a diagnostic tool.

## Future work

Participant-level cross-validation, using all 1,224 recordings and the extended VOC-ALS version, adding acoustic features, and analyzing performance by dysarthria severity.

## Authors

Marcela Valles · Frida Olmedo · Andrés Andazola · César Gandarilla

Advisor: Carlos Eduardo Cañedo Figueroa
