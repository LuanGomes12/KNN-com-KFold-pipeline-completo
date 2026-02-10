import numpy as np
from knn_model import KNN_manual

class KFoldValidation:
    """
    Implementação manual de validação K-Fold
    compatível com a classe KNN_manual.
    """

    def __init__(self, k_folds=5, k_neighbors=5, random_seed=42):
        self.k_folds = k_folds
        self.k_neighbors = k_neighbors
        self.random_seed = random_seed

    # Divisão dos Folds
    def _split_folds(self, X, y):
        np.random.seed(self.random_seed)

        n_samples = len(X)
        indices = np.arange(n_samples)

        # Embaralhar
        np.random.shuffle(indices)

        # Dividir em K partes
        folds = np.array_split(indices, self.k_folds)

        return folds
    
    # Acurácia
    def _accuracy(self, y_true, y_pred):
        return np.sum(y_true == y_pred)/len(y_true)
    

    # Execuação do K-Fold
    def run(self, X, y):
        folds = self._split_folds(X, y)

        accuracies = []

        print(f"\nValidacao K-Fold -> {self.k_folds} folds")
        print(f"K do KNN -> {self.k_neighbors}\n")

        for i in range(self.k_folds):
            # Índices de teste
            test_idx = folds[i]

            # Índices de treino (todos menos o fold atual)
            train_idx = np.concatenate([folds[j] for j in range(self.k_folds) if j != i])

            # Separar dados
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]

            # Instanciar KNN
            knn = KNN_manual(k=self.k_neighbors)

            # Treinar
            knn.fit(X_train, y_train)

            # Predizer
            y_pred = knn.predict(X_test)

            # Calcular acurácia
            acc = self._accuracy(y_test, y_pred)
            accuracies.append(acc)

            print(f"Fold {i+1} -> Acuracia: {acc:.4f}")

        # Resultado final
        media = np.mean(accuracies)

        print("\nAcuracia media:", round(media, 4))

        return accuracies, media, y_test, y_pred