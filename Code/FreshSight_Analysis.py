# FreshSight Foods - COMP1921 analysis
# Khai Dao, 001428297
# The same code as FreshSight_Analysis.ipynb, for running without Jupyter.
# Run it from inside the Code folder.

try:
    from IPython.display import display
except ImportError:
    display = print

# Can ML help FreshSight sort its produce?

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             recall_score, precision_score, f1_score, accuracy_score,
                             balanced_accuracy_score, make_scorer, precision_recall_fscore_support)
from sklearn.base import clone
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import json

warnings.filterwarnings('ignore')
SEED = 42
DATA = Path('../Dataset')
FIGS = Path('../Figures_v2')
FIGS.mkdir(exist_ok=True)
OUT = Path('../Outputs_v2')
OUT.mkdir(exist_ok=True)
CLASSES = ['Fresh', 'Borderline', 'Spoiled']
sns.set_theme(style='whitegrid', context='notebook')
PALETTE = {'Fresh': '#2e8b57', 'Borderline': '#e0a100', 'Spoiled': '#c0392b'}

# saves each figure into Figures_v2 as well as showing it
def save(fig, name):
    for a in fig.axes:
        if a.images:
            a.grid(False)
    fig.tight_layout()
    fig.savefig(FIGS / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.show()

# recall for one class, e.g. the share of real Spoiled items that were caught
def recall_for(label, y_true, y_pred):
    return recall_score(y_true, y_pred, labels=[label], average='macro')

main = pd.read_csv(DATA / 'FreshSight_Main_Dataset_2026_27.csv')
dictionary = pd.read_csv(DATA / 'FreshSight_Data_Dictionary_2026_27.csv')
print(main.shape)
dictionary

# Part A: Exploring the data
# A1. Checking the data is clean (report Table A1)

print('Missing values:', int(main.isna().sum().sum()))
print('Duplicate rows:', int(main.duplicated().sum()))
print('Duplicate sample IDs:', int(main.sample_id.duplicated().sum()))
num_cols_all = main.select_dtypes('number').columns
ranges = main[num_cols_all].agg(['min', 'max', 'mean']).T.round(2)
ranges.to_csv(OUT / 'A1_numeric_ranges.csv')
ranges

# A2. How rare Spoiled items are (Finding 1, Figure 1)

counts = main.quality_label.value_counts().reindex(CLASSES)
balance = pd.DataFrame({'count': counts, 'percent': (counts / len(main) * 100).round(1)})
balance.to_csv(OUT / 'A2_class_balance.csv')
display(balance)
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(CLASSES, counts, color=[PALETTE[c] for c in CLASSES])
for i, v in enumerate(counts):
    ax.text(i, v + 15, f'{v} ({v/len(main):.1%})', ha='center')
ax.set_ylabel('Number of items')
ax.set_title('Quality label distribution (main dataset)')
save(fig, 'Figure_1_class_balance')

# A3. How Fresh, Borderline and Spoiled items differ (Figure 2)

key = ['days_since_delivery', 'firmness_score', 'color_quality_score',
       'surface_spots_pct', 'moisture_loss_pct', 'bruise_area_pct']
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.ravel(), key):
    sns.boxplot(data=main, x='quality_label', y=col, order=CLASSES, palette=PALETTE, ax=ax)
    ax.set_xlabel('')
fig.suptitle('Key quality measurements by class', y=1.02)
save(fig, 'Figure_2_features_by_class')
means = main.groupby('quality_label')[key + ['mold_indicator']].mean().reindex(CLASSES).T.round(2)
means.to_csv(OUT / 'A3_class_means.csv')
means

# A4. Can the mould flag be trusted? (Finding 2, Figure 3)

mould = pd.crosstab(main.mold_indicator, main.quality_label).reindex(columns=CLASSES)
mould.index = ['No mould (0)', 'Mould detected (1)']
mould.to_csv(OUT / 'A4_mould_crosstab.csv')
display(mould)
fig, ax = plt.subplots(figsize=(6, 4))
mould.T.plot(kind='bar', ax=ax, color=['#9aa5b1', '#5b2c6f'])
ax.set_title('Mould flag by quality label')
ax.set_xlabel('')
ax.set_ylabel('Items')
ax.tick_params(axis='x', rotation=0)
save(fig, 'Figure_3_mould_by_class')
print('Fresh items flagged with mould:', mould.loc['Mould detected (1)', 'Fresh'])
print('Spoiled items with NO mould flag:', mould.loc['No mould (0)', 'Spoiled'])

# A5. Photo conditions (Finding 3, Figure 4)

cond = pd.crosstab(main.image_condition, main.quality_label).reindex(columns=CLASSES)
cond['total'] = cond.sum(1)
cond['share_of_data_%'] = (cond.total / len(main) * 100).round(1)
cond.to_csv(OUT / 'A5_image_condition.csv')
display(cond)
img = ['image_sharpness', 'occlusion_pct', 'image_brightness', 'background_complexity']
display(main.groupby('image_condition')[img].mean().round(1))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(data=main, x='image_sharpness', hue='image_condition', ax=axes[0], bins=30)
sns.histplot(data=main, x='occlusion_pct', hue='image_condition', ax=axes[1], bins=30)
fig.suptitle('Image quality by capture condition (main dataset)', y=1.03)
save(fig, 'Figure_4_image_condition')

# A6. Correlations and origin region (Figure A1, Table A2)

fig, ax = plt.subplots(figsize=(10, 8))
corr = main[num_cols_all].corr()
sns.heatmap(corr, cmap='RdBu_r', center=0, annot=True, fmt='.2f', annot_kws={'size': 7}, ax=ax)
ax.set_title('Correlation between numeric variables')
save(fig, 'Figure_A1_correlation')

region = pd.crosstab(main.origin_region, main.quality_label, normalize='index').reindex(columns=CLASSES).round(3)
region.to_csv(OUT / 'A6_origin_region.csv')
display(region)
display(main.groupby('produce_type').weight_g.describe().round(1))

# Part B: Two competing models
# B1. Preparing the data and splitting it (Section 3.1, Table B1)

# columns the model doesn't get to see
DROP = ['sample_id', 'quality_label', 'origin_region']
CAT = ['produce_type', 'packaging_type', 'store_zone', 'background_type', 'image_condition']
X = main.drop(columns=DROP); y = main.quality_label
NUM = [c for c in X.columns if c not in CAT]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print('Train:', X_train.shape, y_train.value_counts().to_dict())
print('Test :', X_test.shape, y_test.value_counts().to_dict())

# Spoiled recall on its own, because missing a spoiled item is the worst mistake
spoiled_recall = make_scorer(recall_score, labels=['Spoiled'], average='macro')
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

lr_pipe = Pipeline([
    ('prep', ColumnTransformer([('num', StandardScaler(), NUM),
                                ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)])),
    ('clf', LogisticRegression(max_iter=3000, class_weight='balanced'))])
rf_pipe = Pipeline([
    ('prep', ColumnTransformer([('num', 'passthrough', NUM),
                                ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)])),
    ('clf', RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                   random_state=SEED, n_jobs=-1))])

scoring = {'macro_f1': 'f1_macro', 'spoiled_recall': spoiled_recall}
lr_search = GridSearchCV(lr_pipe, {'clf__C': [0.01, 0.1, 1, 10]},
                         scoring=scoring, refit='macro_f1', cv=cv).fit(X_train, y_train)
rf_search = GridSearchCV(rf_pipe, {'clf__max_depth': [None, 6, 10], 'clf__min_samples_leaf': [1, 3, 5]},
                         scoring=scoring, refit='macro_f1', cv=cv, n_jobs=-1).fit(X_train, y_train)
models = {'Logistic Regression': lr_search, 'Random Forest': rf_search}
for name, search in models.items():
    print(name, search.best_params_)

# B2. Tuning, overfitting check and test results (Table 3, Figure 5)

def summarise(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, average='macro'),
        'recall_Fresh': recall_for('Fresh', y_true, y_pred),
        'recall_Borderline': recall_for('Borderline', y_true, y_pred),
        'recall_Spoiled': recall_for('Spoiled', y_true, y_pred),
        'precision_Spoiled': precision_score(y_true, y_pred, labels=['Spoiled'], average='macro', zero_division=0),
        'critical_errors (Spoiled->Fresh)': int(cm[2, 0]),
        'items_sent_to_Spoiled': int((pd.Series(y_pred) == 'Spoiled').sum()),
    }

rows = {}
for name, search in models.items():
    best = search.best_index_
    cv_res = search.cv_results_
    row = {'cv_macro_f1': f"{cv_res['mean_test_macro_f1'][best]:.3f} ± {cv_res['std_test_macro_f1'][best]:.3f}",
           'cv_spoiled_recall': f"{cv_res['mean_test_spoiled_recall'][best]:.3f} ± {cv_res['std_test_spoiled_recall'][best]:.3f}",
           'train_macro_f1': round(f1_score(y_train, search.predict(X_train), average='macro'), 3)}
    row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarise(y_test, search.predict(X_test)).items()})
    rows[name] = row
comparison = pd.DataFrame(rows)
comparison.to_csv(OUT / 'B2_model_comparison.csv')
comparison

for name, search in models.items():
    print(name)
    print(classification_report(y_test, search.predict(X_test), labels=CLASSES, digits=3))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, search) in zip(axes, models.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, search.predict(X_test), labels=CLASSES, ax=ax,
                                            cmap='Blues', colorbar=False)
    ax.set_title(name)
fig.suptitle('Test set confusion matrices', y=1.02)
save(fig, 'Figure_5_test_confusion')

# B3. What each model relies on (Figure 7)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
imp_tables = {}
for ax, (name, search) in zip(axes, models.items()):
    pi = permutation_importance(search.best_estimator_, X_test, y_test, scoring='f1_macro',
                                n_repeats=20, random_state=SEED, n_jobs=-1)
    importance = pd.Series(pi.importances_mean, index=X_test.columns).sort_values()
    imp_tables[name] = importance
    importance.tail(10).plot(kind='barh', ax=ax, color='#4c72b0')
    ax.set_title(name)
    ax.set_xlabel('Drop in macro F1 when shuffled')
fig.suptitle('Permutation importance (top 10 features)', y=1.02)
save(fig, 'Figure_7_importance')
pd.DataFrame(imp_tables).round(4).to_csv(OUT / 'B3_permutation_importance.csv')

# B4. Checking the results hold up - repeated CV and bootstrap (Table 3, Figure 6)

repeated = {'Logistic Regression': [], 'Random Forest': []}
for r in range(10):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
    for tr, va in folds.split(X_train, y_train):
        for name, search in models.items():
            fold_model = clone(search.best_estimator_).fit(X_train.iloc[tr], y_train.iloc[tr])
            predicted = fold_model.predict(X_train.iloc[va])
            repeated[name].append({'spoiled_recall': recall_for('Spoiled', y_train.iloc[va], predicted),
                                   'macro_f1': f1_score(y_train.iloc[va], predicted, average='macro')})
rep_df = pd.concat({k: pd.DataFrame(v) for k, v in repeated.items()}, names=['model', 'fold']).reset_index(level=0)
rep_summary = rep_df.groupby('model').agg(['mean', lambda x: np.percentile(x, 2.5), lambda x: np.percentile(x, 97.5)]).round(3)
rep_summary.columns = [f'{a}_{b}' for a, b in zip(rep_summary.columns.get_level_values(0), ['mean', 'p2.5', 'p97.5'] * 2)]
rep_summary.to_csv(OUT / 'B4_repeated_cv.csv')
display(rep_summary)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, title in zip(axes, ['spoiled_recall', 'macro_f1'], ['Spoiled recall', 'Macro F1']):
    sns.boxplot(data=rep_df, x='model', y=metric, ax=ax, palette=['#4c72b0', '#dd8452'])
    sns.stripplot(data=rep_df, x='model', y=metric, ax=ax, color='black', size=2.5, alpha=0.5)
    ax.set_title(f'{title} across 50 CV folds')
    ax.set_xlabel('')
save(fig, 'Figure_6_repeated_cv')

rng = np.random.default_rng(SEED)
test_truth = y_test.values
preds = {n: search.predict(X_test) for n, search in models.items()}
boot = []
# resample the test set 2000 times, skipping any sample with no Spoiled items in it
for _ in range(2000):
    i = rng.integers(0, len(test_truth), len(test_truth))
    if (test_truth[i] == 'Spoiled').sum() == 0:
        continue
    boot.append({n: recall_for('Spoiled', test_truth[i], p[i]) for n, p in preds.items()})
boot = pd.DataFrame(boot)
ci = boot.quantile([0.025, 0.975]).T.round(2)
ci.columns = ['CI_low', 'CI_high']
ci['P(LR better than RF)'] = round((boot['Logistic Regression'] > boot['Random Forest']).mean(), 3)
ci.to_csv(OUT / 'B4_bootstrap_test_spoiled_recall.csv')
ci

# B5. Expected cost of each model's mistakes (Table 2 weights, Table 3)

# weights from Table 2 in the report, columns are the prediction (Fresh, Borderline, Spoiled)
# selling a spoiled item as fresh costs the most
COST = np.array([[0, 1, 2],    # true Fresh
                 [3, 0, 1],    # true Borderline
                 [20, 8, 0]])  # true Spoiled

def expected_cost(y_true, y_pred, cost=COST):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return (cm * cost).sum() / len(y_true) * 100

cost_rows = {}
for name, search in models.items():
    row = {}
    for w in [10, 20, 50]:
        c = COST.copy()
        c[2, 0] = w
        row[f'cost per 100 items (Spoiled->Fresh = {w})'] = round(expected_cost(y_test, search.predict(X_test), c), 1)
    cost_rows[name] = row
cost_df = pd.DataFrame(cost_rows)
cost_df.to_csv(OUT / 'B5_expected_cost.csv')
cost_df

# B6. Does it work as well for every produce type? (Table B2)

by_item = pd.DataFrame({'true': y_test.values, 'pred': models['Logistic Regression'].predict(X_test), 'produce': X_test.produce_type.values})
by_produce = by_item.groupby('produce').apply(lambda g: pd.Series({
    'n': len(g), 'accuracy': (g.true == g.pred).mean(),
    'spoiled_items': int((g.true == 'Spoiled').sum()),
    'spoiled_caught': int(((g.true == 'Spoiled') & (g.pred == 'Spoiled')).sum())})).round(2)
by_produce.to_csv(OUT / 'B6_by_produce.csv')
by_produce

# B7. Choosing the model (Section 3.4)

# logistic regression catches more spoiled items, so it's the one I kept
SELECTED = 'Logistic Regression'
model = models[SELECTED].best_estimator_
print('Selected:', SELECTED, models[SELECTED].best_params_)

# B7b. Results for each class on the test set (Table B3)

rows = []
for name, search in models.items():
    p, r, f, n = precision_recall_fscore_support(y_test, search.predict(X_test), labels=CLASSES, zero_division=0)
    for c, pi, ri, fi, ni in zip(CLASSES, p, r, f, n):
        rows.append({'model': name, 'class': c, 'precision': round(pi, 3), 'recall': round(ri, 3), 'f1': round(fi, 3), 'support': int(ni)})
per_class = pd.DataFrame(rows)
per_class.to_csv(OUT / 'B7_per_class_test.csv', index=False)
per_class

# Part C: Challenge Set, failures and the fix
# C1. How the model does on the Challenge Set (Table 4, Figure 8)

challenge = pd.read_csv(DATA / 'FreshSight_Challenge_Set_2026_27.csv')
Xc = challenge.drop(columns=DROP)
yc = challenge.quality_label
print(challenge.shape, yc.value_counts().to_dict())
pred_c = model.predict(Xc)

def summary_plus(y_true, y_pred):
    d = summarise(y_true, y_pred)
    d['expected_cost_per_100'] = expected_cost(y_true, y_pred)
    return d

test_vs_challenge = pd.DataFrame({'Original test set': summary_plus(y_test, model.predict(X_test)),
                                  'Challenge Set': summary_plus(yc, pred_c)}).round(3)
test_vs_challenge.to_csv(OUT / 'C1_test_vs_challenge.csv')
display(test_vs_challenge)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay.from_predictions(yc, pred_c, labels=CLASSES, ax=ax, cmap='Oranges', colorbar=False)
ax.set_title('Challenge Set (selected model, before revision)')
save(fig, 'Figure_8_challenge_confusion')

# C1b. How different the Challenge Set is (Figure 9)

shift_cols = ['image_sharpness', 'occlusion_pct', 'image_brightness', 'background_complexity',
              'days_since_delivery', 'moisture_loss_pct']
shift = pd.DataFrame({'Main': main[shift_cols].mean(), 'Challenge': challenge[shift_cols].mean()}).round(2)
shift.loc['% Difficult images'] = [round((main.image_condition == 'Difficult').mean() * 100, 1),
                                   round((challenge.image_condition == 'Difficult').mean() * 100, 1)]
shift.loc['max occlusion_pct'] = [main.occlusion_pct.max(), challenge.occlusion_pct.max()]
shift.loc['min image_brightness'] = [main.image_brightness.min(), challenge.image_brightness.min()]
shift.to_csv(OUT / 'C1b_distribution_shift.csv')
display(shift)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
both = pd.concat([main.assign(dataset='Main'), challenge.assign(dataset='Challenge')])
for ax, col in zip(axes, ['image_sharpness', 'occlusion_pct', 'image_brightness']):
    sns.kdeplot(data=both, x=col, hue='dataset', common_norm=False, fill=True, ax=ax)
fig.suptitle('Image conditions: main data vs Challenge Set', y=1.03)
save(fig, 'Figure_9_distribution_shift')

# C2. Where it goes wrong (Patterns 1 and 2)

probs_c = model.predict_proba(Xc)
class_names = list(model.classes_)
results_c = challenge.copy()
results_c['predicted'] = pred_c
results_c['confidence'] = probs_c.max(1)
for c in class_names:
    results_c[f'p_{c}'] = probs_c[:, class_names.index(c)]
results_c['correct'] = results_c.predicted == results_c.quality_label
results_c['error_type'] = np.where(results_c.correct, 'Correct', results_c.quality_label + ' -> ' + results_c.predicted)
errors = results_c.error_type.value_counts()
errors.to_csv(OUT / 'C2_error_types.csv')
display(errors)
look = ['days_since_delivery', 'firmness_score', 'surface_spots_pct', 'mold_indicator', 'moisture_loss_pct',
        'image_sharpness', 'occlusion_pct', 'image_brightness', 'p_Spoiled', 'confidence']
spoiled_profile = results_c[results_c.quality_label == 'Spoiled'].groupby('predicted')[look].mean().round(2).T
spoiled_profile.to_csv(OUT / 'C2_missed_spoiled_profile.csv')
display(spoiled_profile)
fresh_profile = results_c[results_c.quality_label == 'Fresh'].groupby('predicted')[look].mean().round(2).T
fresh_profile.to_csv(OUT / 'C2_fresh_profile.csv')
display(fresh_profile)
spoiled_by_condition = results_c[results_c.quality_label == 'Spoiled'].groupby('image_condition').apply(lambda g: pd.Series({'n': len(g), 'caught': int((g.predicted == 'Spoiled').sum())}))
spoiled_by_condition.to_csv(OUT / 'C2_spoiled_by_condition.csv')
display(spoiled_by_condition)
critical = results_c[(results_c.quality_label == 'Spoiled') & (results_c.predicted == 'Fresh')]
critical.to_csv(OUT / 'C2_critical_errors.csv', index=False)
display(critical[['sample_id', 'produce_type', 'image_condition'] + look])

# C2b. Can the confidence still be trusted? (Pattern 3, Figure 10)

def calib(X_in, y_in, model_in):
    probs = model_in.predict_proba(X_in)
    labels = list(model_in.classes_)
    conf = probs.max(1)
    ok = np.array(labels)[probs.argmax(1)] == y_in.values
    Y = np.stack([(y_in.values == c) for c in labels], 1).astype(float)
    brier = ((probs - Y) ** 2).sum(1).mean()
    bins = pd.cut(conf, [0, .6, .7, .8, .9, 1.0])
    table = pd.DataFrame({'bin': bins, 'conf': conf, 'ok': ok}).groupby('bin').agg(n=('ok', 'size'), mean_conf=('conf', 'mean'), accuracy=('ok', 'mean'))
    return brier, table, conf, ok

cal_rows = {}
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0.4, 1], [0.4, 1], ls='--', c='grey', label='Perfect calibration')
for name, X_in, y_in, col in [('Test set', X_test, y_test, '#4c72b0'), ('Challenge Set', Xc, yc, '#c0392b')]:
    brier, table, conf, ok = calib(X_in, y_in, model)
    cal_rows[name] = {'Brier score': round(brier, 3), 'mean confidence': round(conf.mean(), 3), 'accuracy': round(ok.mean(), 3),
                      'conf when right': round(conf[ok].mean(), 3), 'conf when wrong': round(conf[~ok].mean(), 3)}
    ax.plot(table.mean_conf, table.accuracy, marker='o', color=col, label=f'{name} (Brier {brier:.2f})')
    table.round(3).to_csv(OUT / f"C2b_calibration_{name.split()[0].lower()}.csv")
ax.set_xlabel('Model confidence')
ax.set_ylabel('Actual accuracy')
ax.legend()
ax.set_title('Reliability of model confidence')
save(fig, 'Figure_10_calibration')
cal = pd.DataFrame(cal_rows)
cal.to_csv(OUT / 'C2b_calibration_summary.csv')
cal

# C2c. Why it happens - the model learned a shortcut from the photos (Figure 11)

names = model.named_steps['prep'].get_feature_names_out()
coef = pd.DataFrame(model.named_steps['clf'].coef_.T, index=[n.split('__', 1)[1] for n in names], columns=model.classes_)
coef.round(3).to_csv(OUT / 'C2c_coefficients.csv')
CAPTURE_NUM = ['image_brightness', 'image_contrast', 'image_sharpness', 'occlusion_pct', 'background_complexity']
CAPTURE_CAT = ['background_type', 'image_condition']

# True for the 7 photo capture variables (red bars in Figure 11)
def is_capture(n):
    return any(n.startswith(k) for k in CAPTURE_NUM + CAPTURE_CAT)

sp_coef = coef['Spoiled'].sort_values()
top = pd.concat([sp_coef.head(8), sp_coef.tail(8)])
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh(top.index, top.values, color=['#c0392b' if is_capture(n) else '#7f8c8d' for n in top.index])
ax.axvline(0, c='black', lw=0.8)
ax.set_xlabel('Coefficient for Spoiled (standardised)')
ax.set_title('What pushes the model towards or away from Spoiled (red = photo capture variables)')
save(fig, 'Figure_11_shortcut_coefficients')
print(sp_coef.round(2).to_string())

# C3. Fixing it by dropping the photo variables (Table 5, Table D1)

NUM_R = [c for c in NUM if c not in CAPTURE_NUM]
CAT_R = [c for c in CAT if c not in CAPTURE_CAT]

def lr_pipe_for(num, cat, cw='balanced'):
    return Pipeline([('prep', ColumnTransformer([('num', StandardScaler(), num),
                                                 ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])),
                     ('clf', LogisticRegression(max_iter=3000, C=models[SELECTED].best_params_['clf__C'], class_weight=cw))])

# the revised model (option D) - same settings, photo variables left out
revised = lr_pipe_for(NUM_R, CAT_R).fit(X_train, y_train)

# balanced weights from the training labels only, then Spoiled tripled (option B)
counts = y_train.value_counts()
spoiled_x3_weights = {c: len(y_train) / (3 * counts[c]) for c in counts.index}
spoiled_x3_weights['Spoiled'] *= 3
oof_base = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba')
class_list = list(model.classes_)

# call it Spoiled whenever the Spoiled probability is at least t
def apply_threshold(probs, t):
    predicted = np.array(class_list)[probs.argmax(1)].astype(object)
    predicted[probs[:, class_list.index('Spoiled')] >= t] = 'Spoiled'
    return predicted

# the baseline plus the four fixes compared in Table 5
alts = {
    'Baseline (selected model)': model,
    'A. Spoiled threshold 0.25': None,
    'B. Spoiled class weight x3': lr_pipe_for(NUM, CAT, spoiled_x3_weights),
    'C. SMOTE oversampling': ImbPipeline([
        ('prep', ColumnTransformer([('num', StandardScaler(), NUM),
                                    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])),
        ('sm', SMOTE(random_state=SEED)),
        ('clf', LogisticRegression(max_iter=3000, C=0.1))]),
    'D. Remove photo capture variables (chosen)': lr_pipe_for(NUM_R, CAT_R),
}
rows = {}
for name, model_in in alts.items():
    if name.startswith('A.'):
        oof_pred = apply_threshold(oof_base, 0.25)
        test_pred = apply_threshold(model.predict_proba(X_test), 0.25)
        challenge_pred = apply_threshold(model.predict_proba(Xc), 0.25)
    else:
        oof_pred = cross_val_predict(model_in, X_train, y_train, cv=cv)
        model_in.fit(X_train, y_train)
        test_pred = model_in.predict(X_test)
        challenge_pred = model_in.predict(Xc)
    rows[name] = {
        'OOF Spoiled recall': recall_for('Spoiled', y_train, oof_pred),
        'OOF macro F1': f1_score(y_train, oof_pred, average='macro'),
        'Test Spoiled recall': recall_for('Spoiled', y_test, test_pred),
        'Test macro F1': f1_score(y_test, test_pred, average='macro'),
        'Test cost /100': expected_cost(y_test, test_pred),
        'Challenge Spoiled recall': recall_for('Spoiled', yc, challenge_pred),
        'Challenge macro F1': f1_score(yc, challenge_pred, average='macro'),
        'Challenge cost /100': expected_cost(yc, challenge_pred)}
alt_df = pd.DataFrame(rows).T.round(3)
alt_df.to_csv(OUT / 'C3_alternatives.csv')
alt_df

# C3b. Picking the threshold for option A (Appendix D)

# the highest threshold that still catches at least 85% of Spoiled items out-of-fold
for t in [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]:
    oof_recall = recall_for('Spoiled', y_train, apply_threshold(oof_base, t))
    print(f'threshold {t}: out-of-fold Spoiled recall {oof_recall:.2f}')

# C4. Before and after the fix (Table 6, Figure 12)

before_after = pd.DataFrame({
    'Test - before': summary_plus(y_test, model.predict(X_test)),
    'Test - after': summary_plus(y_test, revised.predict(X_test)),
    'Challenge - before': summary_plus(yc, model.predict(Xc)),
    'Challenge - after': summary_plus(yc, revised.predict(Xc)),
}).round(3)
before_after.to_csv(OUT / 'C4_before_after.csv')
display(before_after)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, model_in, title in zip(axes, [model, revised], ['Before (all features)', 'After (photo capture variables removed)']):
    ConfusionMatrixDisplay.from_predictions(yc, model_in.predict(Xc), labels=CLASSES, ax=ax, cmap='Oranges', colorbar=False)
    ax.set_title(title)
fig.suptitle('Challenge Set before and after the revision', y=1.02)
save(fig, 'Figure_12_before_after')
revised_pred_c = pd.Series(revised.predict(Xc))
spoiled_check = pd.DataFrame({'cond': challenge.image_condition, 'true': yc, 'pred': revised_pred_c})
print(spoiled_check[spoiled_check.true == 'Spoiled'].groupby('cond').apply(lambda g: f"{(g.pred=='Spoiled').sum()} of {len(g)} caught"))

# Part D: Feeding the prototype
# D1. Photo check and how much staff would need to review (Table 8, Appendix D, Table E1)

# photo check limits from the 1st and 99th percentiles of the training photos
q_lo = X_train[['image_sharpness', 'image_brightness']].quantile(0.01)
q_hi = X_train[['occlusion_pct', 'image_brightness']].quantile(0.99)
bounds = {'min sharpness': q_lo.image_sharpness, 'max occlusion': q_hi.occlusion_pct,
          'min brightness': q_lo.image_brightness, 'max brightness': q_hi.image_brightness}
print({k: round(v, 1) for k, v in bounds.items()})

# the photo quality gate - True means the photo should be retaken
def gate(X_in):
    return ((X_in.image_condition == 'Difficult') | (X_in.image_sharpness < bounds['min sharpness']) |
            (X_in.occlusion_pct > bounds['max occlusion']) | (X_in.image_brightness < bounds['min brightness']) |
            (X_in.image_brightness > bounds['max brightness'])).values

# Spoiled always goes to Check now, then bad photos to Retake,
# then low confidence to Check now, then Discount or Keep
def triage(X_in, model_in):
    probs = model_in.predict_proba(X_in)
    labels = list(model_in.classes_)
    pred = np.array(labels)[probs.argmax(1)]
    conf = probs.max(1)
    g = gate(X_in)
    lane = np.where(pred == 'Spoiled', 'Check now', np.where(g, 'Retake photo', np.where(conf < 0.6, 'Check now',
                    np.where(pred == 'Borderline', 'Suggest discount', 'Keep on sale'))))
    return pred, conf, g, lane

tri_rows = {}
for name, X_in, y_in in [('Test set', X_test, y_test), ('Challenge Set', Xc, yc)]:
    pred, conf, g, lane = triage(X_in, revised)
    truth = y_in.values
    passed = ~g
    tri_rows[name] = {
        'share gated (retake photo)': g.mean(),
        'accuracy on passed photos': (pred[passed] == truth[passed]).mean() if passed.any() else np.nan,
        'accuracy on gated photos': (pred[g] == truth[g]).mean() if g.any() else np.nan,
        'lane: Check now': (lane == 'Check now').mean(), 'lane: Retake photo': (lane == 'Retake photo').mean(),
        'lane: Suggest discount': (lane == 'Suggest discount').mean(), 'lane: Keep on sale': (lane == 'Keep on sale').mean(),
        'accuracy in Keep lane': (pred[lane == 'Keep on sale'] == truth[lane == 'Keep on sale']).mean(),
        'Spoiled items reaching Keep lane': int(((truth == 'Spoiled') & (lane == 'Keep on sale')).sum()),
        'Spoiled items reaching Discount lane': int(((truth == 'Spoiled') & (lane == 'Suggest discount')).sum())}
triage_table = pd.DataFrame(tri_rows).round(3)
triage_table.to_csv(OUT / 'D1_gate_and_triage.csv')
display(triage_table)

probs_revised = revised.predict_proba(Xc)
revised_classes = list(revised.classes_)
challenge_examples = challenge[['sample_id', 'produce_type', 'days_since_delivery', 'firmness_score', 'surface_spots_pct', 'mold_indicator',
                                'image_condition', 'image_sharpness', 'occlusion_pct', 'image_brightness', 'quality_label']].copy()
for c in revised_classes:
    challenge_examples[f'p_{c}'] = probs_revised[:, revised_classes.index(c)]
challenge_examples['predicted'] = np.array(revised_classes)[probs_revised.argmax(1)]
challenge_examples['lane'] = triage(Xc, revised)[3]
# the five Challenge Set examples from Table E1
ids = ['CH-00109', 'CH-00042', 'CH-00006', 'CH-00004', 'CH-00192']
print(challenge_examples.lane.value_counts())
examples = challenge_examples.set_index('sample_id').loc[ids].round(3)
examples.to_csv(OUT / 'D2_prototype_examples.csv')
examples

# D2. Real outputs used in the prototype (screens S3 to S9)

# the 14 items shown in the prototype
PROTO_IDS = ['FS-01080', 'FS-01051', 'FS-00389', 'FS-01579', 'FS-00424', 'FS-01354', 'FS-00815', 'FS-00607', 'FS-00746',
             'CH-00109', 'CH-00042', 'CH-00006', 'CH-00004', 'CH-00192']
# short names for the four groups, as the prototype uses them
LANE_V3 = {'Check now': 'check', 'Retake photo': 'retake', 'Suggest discount': 'discount', 'Keep on sale': 'keep'}

pool = pd.concat([X_test.assign(sample_id=main.loc[X_test.index, 'sample_id'].values, truth=y_test.values),
                  Xc.assign(sample_id=challenge.sample_id.values, truth=np.asarray(yc))], ignore_index=True)
pool = pool.set_index('sample_id').loc[PROTO_IDS].reset_index()
proto_X = pool[X_test.columns]
pred, conf, g, lane = triage(proto_X, revised)
proto_probs = revised.predict_proba(proto_X)
proto_classes = list(revised.classes_)

scaler = revised.named_steps['prep'].named_transformers_['num']
proto_coef = revised.named_steps['clf'].coef_[:, :len(NUM_R)]
z_scores = (proto_X[NUM_R].values - scaler.mean_) / scaler.scale_

# which photo problems to warn about on the item screen (S4)
def photo_issues(r):
    out = []
    if r.image_condition == 'Difficult': out.append('difficult')
    if r.image_sharpness < bounds['min sharpness']: out.append('blurry')
    if r.occlusion_pct > bounds['max occlusion']: out.append('hidden')
    if r.image_brightness < bounds['min brightness']: out.append('dark')
    if r.image_brightness > bounds['max brightness']: out.append('bright')
    return out

items = []
for k, r in pool.iterrows():
    contrib = z_scores[k] * proto_coef[proto_classes.index(pred[k])]
    items.append({
        'id': r.sample_id, 'src': 'challenge' if r.sample_id.startswith('CH') else 'test',
        'produce': r.produce_type, 'zone': r.store_zone, 'pack': r.packaging_type, 'days': int(r.days_since_delivery),
        'firm': round(float(r.firmness_score), 1), 'spots': round(float(r.surface_spots_pct), 1),
        'bruise': round(float(r.bruise_area_pct), 1), 'mould': int(r.mold_indicator), 'moist': round(float(r.moisture_loss_pct), 1),
        'colour': round(float(r.color_quality_score), 1), 'temp': round(float(r.storage_temp_c), 1),
        'hum': round(float(r.humidity_pct), 1), 'weight': round(float(r.weight_g), 1),
        'sharp': round(float(r.image_sharpness), 1), 'occ': round(float(r.occlusion_pct), 1), 'bright': round(float(r.image_brightness), 1),
        'photo': photo_issues(r), 'p': {c: round(float(proto_probs[k, i]), 3) for i, c in enumerate(proto_classes)},
        'pred': pred[k], 'conf': round(float(conf[k]), 3), 'lane': LANE_V3[lane[k]],
        'top': [NUM_R[j] for j in np.argsort(-contrib)[:3] if contrib[j] > 0], 'truth': r.truth})

proto = {'items': items, 'bounds': {'sh': round(bounds['min sharpness'], 1), 'oc': round(bounds['max occlusion'], 1),
                                    'bl': round(bounds['min brightness'], 1), 'bh': round(bounds['max brightness'], 1)}}
with open(OUT / 'D2_prototype_items.json', 'w') as f:
    json.dump(proto, f)
pd.DataFrame(items)[['id', 'produce', 'pred', 'conf', 'lane', 'truth']]

# D3. The review flag in prototype version 1 (Section 5.2, Table F1)

# version 1 flagged an item for review if the model was less than 70% sure,
# predicted Spoiled, or the photo was Difficult
for name, X_in in [('Test set', X_test), ('Challenge Set', Xc)]:
    probs = revised.predict_proba(X_in)
    v1_pred = np.array(revised.classes_)[probs.argmax(1)]
    flagged = (probs.max(1) < 0.7) | (v1_pred == 'Spoiled') | (X_in.image_condition == 'Difficult').values
    print(f'{name}: review flag on {flagged.mean():.0%} of items')
