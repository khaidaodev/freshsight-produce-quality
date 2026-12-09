# FreshSight: can machine learning help sort fresh produce safely?

FreshSight looks at whether a model can help shop staff sort produce into **Fresh**, **Borderline** or **Spoiled** from image and sensor measurements, and how far that model can actually be trusted.

The model is only half of it. The other half is what happens when the photos get worse, why the model breaks, and how to design a tool that keeps a person in charge of the final call.

**Live prototype:** https://freshsight-prototype.pages.dev
**Walkthrough video (2 min):** https://youtu.be/hp3S0CaFuHk
**Full write-up:** [Report/FreshSight_report.pdf](Report/FreshSight_report.pdf)

![Prototype screens](images/prototype.png)

## The rule I worked to

**Food safety first.** Calling a spoiled item Fresh is the one mistake that can make someone ill, so I judged everything on three things, not accuracy:

- **Spoiled recall:** how many spoiled items get caught.
- **Spoiled-to-Fresh errors:** the worst kind of mistake.
- **Expected cost per 100 items:** every mistake weighted by how bad it is, so a missed spoiled item costs 20 and a good item wrongly discounted costs 1.

## What I found

### 1. Accuracy picked the wrong model

I compared logistic regression with a random forest, using a leakage-safe scikit-learn pipeline and stratified cross-validation.

| | Logistic regression | Random forest |
|---|---|---|
| Accuracy | 0.722 | **0.761** |
| Spoiled items caught (test set) | **10 of 12** | 6 of 12 |
| Spoiled recall, 10 x 5-fold CV | **0.79** | 0.49 |
| Expected cost per 100 items | **49.4** | 53.9 |

On accuracy alone the forest wins. On the thing that matters, it misses half the spoiled items. With only 12 spoiled items in the test set, I didn't trust one split, so I backed it up with repeated cross-validation and a bootstrap. Logistic regression came out ahead in 98.7% of bootstrap resamples, and stayed cheaper whichever way I weighted the costs.

![Repeated cross-validation](images/repeated_cv.png)

### 2. It fell apart on harder photos, and I found out why

On a separate challenge set taken in poor conditions, Spoiled recall dropped from **0.83 to 0.27**. 85% of those photos were "Difficult", against 9% in the training data.

The coefficients showed what had happened. Almost no spoiled training items had a difficult photo, so the model had learned a shortcut: a bad photo means good produce. 6 of the 16 strongest influences describe the camera, not the fruit.

![What pushes the model towards Spoiled](images/shortcut_coefficients.png)

### 3. Fixing the cause beat the usual tricks

I tested four fixes on the training data first, then on the test and challenge sets.

| Fix | Challenge Spoiled recall | Challenge cost |
|---|---|---|
| None (baseline) | 0.27 | 108.0 |
| Lower the Spoiled threshold | 0.58 | 90.0 |
| Triple the Spoiled class weight | 0.50 | 94.0 |
| SMOTE oversampling | 0.27 | 105.0 |
| **Remove the photo capture variables** | **0.73** | **86.7** |

The usual fixes just lower the bar for saying Spoiled, so the shortcut stays. SMOTE did nothing at all, because its synthetic items come from the same clean photos. Removing the camera variables made the model judge the produce instead of the photo. Photo quality then became a reason to retake the picture, using a simple gate set from the training data.

![Before and after the fix](images/before_after.png)

### 4. A tool that keeps people in charge

The prototype went through three rounds of changes, driven by a heuristic evaluation and a cognitive walkthrough:

- Suggested actions in plain words instead of raw probabilities.
- A photo check that sends unreliable photos back for a retake.
- A triage list with the riskiest items first.
- Logged decisions with reasons, so every override can be audited.
- A supervisor pause button for when a store misses its weekly targets.

It's built from real model outputs exported by the notebook.

## What it doesn't prove

- **Small numbers.** The challenge result rests on 26 spoiled items and the test result on 12, so the size of the gains is uncertain even where the direction held.
- **Optimistic "after" results.** The challenge set shaped the fix, so its scores need confirming on fresh data.
- **No real users.** The prototype was evaluated with inspection methods, not with staff.

That's why my recommendation is a supervised pilot, not a rollout.

## What's in the repo

```
Code/FreshSight_Analysis.ipynb   full analysis, with every output saved
Code/FreshSight_Analysis.py      the same code as a plain script
Dataset/                         main dataset (1,800 items), challenge set (300) and data dictionary
Prototype/prototype_v3.1.html    the working prototype, opens in any browser
Report/FreshSight_report.pdf     the full write-up
requirements.txt                 pinned package versions
```

## Running it

You need Python 3.10 or newer. I used 3.10.12.

```
pip install -r requirements.txt
cd Code
python FreshSight_Analysis.py
```

Or open `Code/FreshSight_Analysis.ipynb` in Jupyter and click Run All.

- Run it from inside the `Code` folder, because it looks for the data in `../Dataset`.
- It saves every chart to `Figures_v2` and every results table to `Outputs_v2`, next to `Code`.
- The seed is fixed at 42 and the versions are pinned, so the numbers match the report exactly.
- A full run takes a few minutes, mostly for the repeated cross-validation and the bootstrap.

## Built with

Python, scikit-learn, imbalanced-learn, pandas, NumPy, Matplotlib, seaborn, and HTML, CSS and JavaScript for the prototype.
