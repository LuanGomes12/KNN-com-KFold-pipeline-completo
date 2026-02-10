from features import build_features_matrix
from knn_model import KNN_manual
import numpy as np
from validation import KFoldValidation
from utils import evaluate_model

X, y = build_features_matrix("data/InputData.mat", "data/OutputData.mat")

# Instanciar validação
validator = KFoldValidation(k_folds=5, k_neighbors=7, random_seed=42)

# Rodar validação
accuracies, media, y_true, y_pred = validator.run(X, y)

results = evaluate_model(y_true, y_pred)
print("\nResumo final:")
print(results)

# idx = np.random.permutation(len(X))

# X = X[idx]
# y = y[idx]

# X_train, X_test = X[:100], X[100:]
# y_train, y_test = y[:100], y[100:]


# knn = KNN_manual(k=5)
# knn.fit(X_train, y_train)
# pred = knn.predict(X_test)
# acc = np.mean(pred == y_test)

# print(f"Acuracia: {acc*100:.2f}%")