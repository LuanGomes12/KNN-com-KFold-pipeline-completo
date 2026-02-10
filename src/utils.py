import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import(
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score, 
    classification_report
)

# Avaliação completa do modelo
def evaluate_model(y_true, y_pred, save_path="./results"):
    """
    Calcula métricas de classificação e gera artefatos visuais.


    Parameters
    ----------
    y_true : ndarray
    Rótulos reais
    y_pred : ndarray
    Rótulos preditos
    save_path : str
    Caminho para salvar arquivos


    Returns
    -------
    dict
    Dicionário com métricas principais
    """

    # Métricas principais
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted")
    recall = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")

    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Matriz de Confusão")
    plt.colorbar()

    classes = np.unique(y_true)
    plt.xticks(range(len(classes)), classes)
    plt.yticks(range(len(classes)), classes)

    plt.xlabel("Predito")
    plt.ylabel("Real")

    # Valores dentro das células
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")


    plt.tight_layout()
    plt.savefig(f"{save_path}/confusion_matrix.png", dpi=300)
    plt.close()

    # Relatório completo
    report = classification_report(y_true, y_pred)

    with open(f"{save_path}/metrics.txt", "w", encoding="utf-8") as f:
        f.write("=== METRICAS DE CLASSIFICACAO ===\n\n")
        f.write(f"Accuracy : {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall : {recall:.4f}\n")
        f.write(f"F1-Score : {f1:.4f}\n\n")
        f.write("=== CLASSIFICATION REPORT ===\n\n")
        f.write(report)


    # Print no terminal
    print("\n=== RESULTADOS ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")


    return {
    "accuracy": acc,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "confusion_matrix": cm
    }
