import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import metrics as met
#Phase 3: Pattern Classification (classical classifiers)
#Only classical classifiers are used (ten of them: SVM with RBF and linear kernels, k-NN, Random Forest, logistic regression, decision tree, Gaussian naive Bayes, LDA, gradient boosting and AdaBoost), with no pre-trained or deep-learning models
#They are shared by classification.py (image level) and classification_roi.py (ROI level)

#==============================
#Task 1: Pattern Classification
#==============================
#--- Section 1: Classifiers ---
#The candidate classifiers and the hyper-parameters searched for each
#Every classifier is a Pipeline that first z-score normalizes the data (fitted on the training data only) and then classifies, and class_weight = "balanced" compensates for unequal class sizes
CLASSIFIERS = {
    "svm": (SVC(kernel = "rbf", class_weight = "balanced"), {"clf__C": [0.5, 1, 4, 16], "clf__gamma": ["scale", 0.01, 0.05]}),
    "knn": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]}),
    "rf": (RandomForestClassifier(n_estimators = 200, class_weight = "balanced", random_state = 0), {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [1, 3]}),
    "svm_linear": (SVC(kernel = "linear", class_weight = "balanced"), {"clf__C": [0.1, 1, 10]}),
    "logreg": (LogisticRegression(class_weight = "balanced", max_iter = 2000), {"clf__C": [0.1, 1, 10]}),
    "tree": (DecisionTreeClassifier(class_weight = "balanced", random_state = 0), {"clf__max_depth": [2, 3, 5], "clf__min_samples_leaf": [1, 3]}),
    "nb": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}),
    "lda": (LinearDiscriminantAnalysis(solver = "lsqr"), {"clf__shrinkage": [None, 0.3, "auto"]}),
    "gb": (GradientBoostingClassifier(random_state = 0), {"clf__n_estimators": [50, 100], "clf__max_depth": [2, 3]}),
    "ada": (AdaBoostClassifier(random_state = 0), {"clf__n_estimators": [50, 100], "clf__learning_rate": [0.5, 1.0]}),
}
#Pipeline (scaler + classifier) for the given classifier name
def make_pipeline(name):
    return Pipeline([("scaler", StandardScaler()), ("clf", CLASSIFIERS[name][0])])
#--- Section 2: 5-fold cross-validation on the training samples ---
#Stratified 5-fold split
#Samples of one patient stay in the same fold when there are at least 5 patients, otherwise a plain stratified split of the samples is used
def make_folds(y, groups, n_splits = 5, seed = 0):
    if len(np.unique(groups)) >= n_splits:
        return StratifiedGroupKFold(n_splits = n_splits, shuffle = True, random_state = seed)
    return StratifiedKFold(n_splits = n_splits, shuffle = True, random_state = seed)
#Chooses the hyper-parameters of one classifier with 5-fold cross-validation (score = F1 of the positive class)
#grids is an optional {name: parameter grid} that replaces the default grids, for example smaller grids when there are few samples
def tune_classifier(name, X, y, groups, seed = 0, grids = None):
    grid = (grids or {}).get(name, CLASSIFIERS[name][1])
    folds = list(make_folds(y, groups, 5, seed).split(X, y, groups))
    search = GridSearchCV(make_pipeline(name), grid, scoring = "f1", cv = folds, refit = True)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_
#Measures accuracy, sensitivity, specificity, precision and F1 of a fitted model on each CV fold (hyper-parameters fixed)
#Returns the list of per-fold metric dictionaries
def cross_validate_model(model, X, y, groups, seed = 0):
    out = []
    for tr, va in make_folds(y, groups, 5, seed).split(X, y, groups):
        model.fit(X[tr], y[tr])
        out.append(met.classification_metrics(y[va], model.predict(X[va])))
    return out
#Mean and standard deviation of every metric over the folds
def summarize_folds(fold_metrics):
    return {k: (float(np.mean([f[k] for f in fold_metrics])), float(np.std([f[k] for f in fold_metrics]))) for k in fold_metrics[0]}
#--- Section 3: Final evaluation on the held-out samples ---
#Predict the test set and return the confusion matrix [[TN, FP], [FN, TP]], the classification metrics and the predictions
def evaluate_model(model, X, y):
    pred = model.predict(X)
    return met.confusion_matrix_2x2(y, pred), met.classification_metrics(y, pred), pred