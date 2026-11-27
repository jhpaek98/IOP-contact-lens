from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')
INPUT_FILE = Path('Human_Feature_data.xlsx')
OUTPUT_DIR = Path('SVM_results')
C_GRID = [0.1, 1, 10, 50, 100, 200, 500, 1000]
GAMMA_GRID = [0.001, 0.01, 0.1, 1, 'scale']
INNER_SCORING = 'balanced_accuracy'
CUSTOM_CMAP = LinearSegmentedColormap.from_list('white_to_darkblue', ['#FFFFFF', '#EDF3FA', '#D6E4F2', '#AEC8E3', '#7FA5CF', '#507EB5', '#2D5D99', '#123F7B'])


def read_feature_sheet(sheet_name):
    df = pd.read_excel(INPUT_FILE, sheet_name=sheet_name, header=1)
    df.columns = [str(c).strip() for c in df.columns]
    if 'task' not in df.columns or 'feature' not in df.columns:
        raise ValueError(f"Missing task or feature column in {sheet_name}")
    subject_cols = [c for c in df.columns if str(c).lower().startswith('sub')]
    if not subject_cols:
        raise ValueError(f'No subject columns found in {sheet_name}')
    df['task'] = df['task'].ffill().astype(str).str.strip()
    df = df.loc[df['feature'].notna() & (df['feature'].astype(str).str.strip() != '')].copy().reset_index(drop=True)
    df['feature'] = df['feature'].astype(str).str.strip()
    df['Feature_name'] = df['task'] + '_' + df['feature']
    duplicate_number = df.groupby('Feature_name').cumcount()
    duplicate_mask = duplicate_number > 0
    df.loc[duplicate_mask, 'Feature_name'] = df.loc[duplicate_mask, 'Feature_name'] + '_duplicate' + (duplicate_number[duplicate_mask] + 1).astype(str)
    values = df[subject_cols].apply(pd.to_numeric, errors='coerce')
    result = values.T.copy()
    result.columns = df['Feature_name'].tolist()
    result.index.name = 'Subject'
    result = result.reset_index()
    feature_part = result.drop(columns=['Subject'])
    keep = feature_part.columns[~feature_part.isna().all(axis=0)].tolist()
    return result[['Subject'] + keep]


def run_classification(sheet_labels, tag):
    class_order = list(sheet_labels.values())
    class_to_int = {name: i for i, name in enumerate(class_order)}
    sheets = {sheet: read_feature_sheet(sheet) for sheet in sheet_labels}
    common_features = [c for c in next(iter(sheets.values())).columns if c != 'Subject']
    for sheet in list(sheets.values())[1:]:
        common_features = [c for c in common_features if c in sheet.columns]
    if not common_features:
        raise ValueError(f'No shared features for {tag}')
    parts, labels, subjects, groups = [], [], [], []
    for sheet_name, class_name in sheet_labels.items():
        sheet = sheets[sheet_name]
        parts.append(sheet[common_features].apply(pd.to_numeric, errors='coerce'))
        labels.extend([class_to_int[class_name]] * len(sheet))
        subjects.extend([f'{sheet_name}_{subject}' for subject in sheet['Subject']])
        groups.extend([class_name] * len(sheet))
    X_df = pd.concat(parts, ignore_index=True)
    X = X_df.to_numpy(dtype=float)
    y = np.asarray(labels, dtype=int)
    pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', decision_function_shape='ovr'))])
    param_grid = {'svm__C': C_GRID, 'svm__gamma': GAMMA_GRID}
    predictions = []
    best_parameters = []
    y_true, y_pred = [], []
    for fold, (train_idx, test_idx) in enumerate(LeaveOneOut().split(X), start=1):
        search = GridSearchCV(pipeline, param_grid, cv=LeaveOneOut(), scoring=INNER_SCORING, refit=True, n_jobs=-1)
        search.fit(X[train_idx], y[train_idx])
        actual = int(y[test_idx[0]])
        predicted = int(search.best_estimator_.predict(X[test_idx])[0])
        y_true.append(actual)
        y_pred.append(predicted)
        row = {'Outer_fold': fold, 'Subject': subjects[test_idx[0]], 'Actual_class': class_order[actual], 'Predicted_class': class_order[predicted], 'Correct': int(actual == predicted), 'Best_C': search.best_params_['svm__C'], 'Best_gamma': search.best_params_['svm__gamma'], 'Inner_balanced_accuracy': search.best_score_}
        predictions.append(row)
        best_parameters.append({key: row[key] for key in ['Outer_fold', 'Subject', 'Best_C', 'Best_gamma', 'Inner_balanced_accuracy']})
        print(f'{tag}: {fold}/{len(X)}', flush=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_order))))
    cm_pct = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    im = ax.imshow(cm, cmap=CUSTOM_CMAP, interpolation='nearest')
    ax.set_xticks(np.arange(len(class_order)))
    ax.set_yticks(np.arange(len(class_order)))
    ax.set_xticklabels(class_order)
    ax.set_yticklabels(class_order)
    ax.set_xlabel('Predicted class', fontsize=13)
    ax.set_ylabel('True class', fontsize=13)
    threshold = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=13, color='white' if cm[i, j] > threshold else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f'SVM_confusion_{tag}.png', dpi=600, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / f'SVM_confusion_{tag}.pdf', bbox_inches='tight')
    plt.close(fig)
    input_df = X_df.copy()
    input_df.insert(0, 'Subject', subjects)
    input_df.insert(1, 'Class', groups)
    performance = pd.DataFrame({'Metric': ['Nested LOOCV accuracy', 'Nested LOOCV balanced accuracy', 'Correct predictions', 'Total subjects'], 'Value': [accuracy, balanced_accuracy, int(np.sum(np.asarray(y_true) == np.asarray(y_pred))), len(y_true)]})
    with pd.ExcelWriter(OUTPUT_DIR / f'SVM_results_{tag}.xlsx', engine='openpyxl') as writer:
        input_df.to_excel(writer, sheet_name='Input_data', index=False)
        pd.DataFrame(predictions).to_excel(writer, sheet_name='Predictions', index=False)
        pd.DataFrame(best_parameters).to_excel(writer, sheet_name='Best_parameters', index=False)
        performance.to_excel(writer, sheet_name='Performance', index=False)
        pd.DataFrame(cm, index=class_order, columns=class_order).to_excel(writer, sheet_name='Confusion_counts')
        pd.DataFrame(cm_pct, index=class_order, columns=class_order).to_excel(writer, sheet_name='Confusion_percent')
        pd.DataFrame(classification_report(y_true, y_pred, labels=list(range(len(class_order))), target_names=class_order, output_dict=True, zero_division=0)).T.to_excel(writer, sheet_name='Classification_report')
    print(f'{tag}: accuracy={accuracy:.4f}, balanced_accuracy={balanced_accuracy:.4f}')
    return {'Group': tag, 'Accuracy': accuracy, 'Balanced_accuracy': balanced_accuracy, 'N': len(y_true)}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [
        run_classification({'Myopia': 'M', 'Glaucoma': 'G', 'M+G': 'G+M'}, '3group'),
        run_classification({'Normal': 'Normal', 'Myopia': 'M', 'Glaucoma': 'G', 'M+G': 'G+M'}, '4group'),
    ]
    pd.DataFrame(results).to_csv(OUTPUT_DIR / 'SVM_performance_summary.csv', index=False)


if __name__ == '__main__':
    main()
