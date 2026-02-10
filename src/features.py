import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import skew, kurtosis, entropy, mode

# Carregar a base de dados
def load_data(input_path: str, output_path: str):

    input_data = loadmat(input_path)
    output_data = loadmat(output_path)

    X = input_data["InputData"].T            # Entrada
    y = output_data["OutputData"].ravel()  # Saída

    return X, y

# Extração das features
def extract_features(X: np.ndarray):
    
    # Média
    media = np.mean(X, axis=1)

    # Kurtose
    kurtose = kurtosis(X, axis=1, fisher=False)

    # Assimetria
    assimetria = skew(X, axis=1)

    # RMS
    #rms = np.sqrt(np.mean(X**2, axis=1))

    # Desvio Padrão
    desvio_padrao = np.std(X, axis=1, ddof=1) # ddof=1 para amostral

    # Variância
    variancia = np.var(X, axis=1)
    
    # Mediana
    mediana = np.median(X, axis=1);

    # Valor Mínimo
    valor_min = np.min(X);

    # Valor Máximo
    valor_max = np.max(X);

    # Entropia e Moda
    n_amostras = X.shape[0]
    entropia = np.zeros(n_amostras)
    moda = np.zeros(n_amostras)

    for i in range(n_amostras):
        pk, _ = np.histogram(X[i, :], bins=10, density=True)
        entropia[i] = entropy(pk + 1e-12) # Evitar log(0)

        res_moda = mode(X[i, :], keepdims=True)
        moda[i] = res_moda.mode[0]

    # Energia e Potência
    energia = np.zeros(n_amostras)
    potencia = np.zeros(n_amostras)

    for i in range (n_amostras):
        amostra_atual = X[i, :]

        energia[i] = np.sum(np.abs(amostra_atual**2))
        potencia[i] = np.mean(np.abs(amostra_atual**2))
    
    # Atributos escolhidos: Assimetria, Desvio Padrão, Entropia, Média,
    # Mediana, Moda, Potência, Valor Máximo, Valor Mínimo, Variância
    features = pd.DataFrame({
        "Assimetria": assimetria,
        "Desvio_Padrao": desvio_padrao,
        "Entropia": entropia,
        "Media": media,
        "Mediana": mediana,
        "Moda": moda,
        "Potencia": potencia,
        "Valor_Max": valor_max,
        "Valor_Min": valor_min,
        "Variancia": variancia
    })
    
    return features


def build_features_matrix(input_path: str, output_path: str):
    X, y = load_data(input_path, output_path)
    features_df = extract_features(X)
    
    return features_df.values, y