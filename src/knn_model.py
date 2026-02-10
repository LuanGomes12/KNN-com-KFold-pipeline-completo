import numpy as np
from collections import Counter

class KNN_manual:
    """
    Implementação manual do K-Nearest Neighbors
    """

    # Inicialização
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    # Treinamento
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y.reshape(-1)

    # Distância Euclidiana
    def _euclidian_distance(self, x1, x2):
        return np.sqrt(np.sum((x1-x2)**2))
    
    # Predição de uma única amostra
    def _predict_sample(self, x_test):
        # Calcular distância para todas as amostras de treino
        distancias = [
            self._euclidian_distance(x_test, x_train)
            for x_train in self.X_train
        ]

        # Ordenar distâncias e obter índices
        ind_ordenados = np.argsort(distancias)

        # Selecionar K vizinhos mais próximos
        K_vizinhos = ind_ordenados[: self.k]

        # Classes dos vizinhos
        classes_vizinhos = self.y_train[K_vizinhos]

        # Votação por maioria (moda)
        contagem = Counter(classes_vizinhos)
        mais_comum = contagem.most_common(1)
        classe_predita = mais_comum[0][0]

        return classe_predita
    
    # Predição para múltiplas amostras
    def predict(self, X_test):
        """
        Prediz classes para várias amostras.
        """

        predicoes= [
            self._predict_sample(x)
            for x in X_test
        ]

        return np.array(predicoes)
