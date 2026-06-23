# src/data_utils.py

from pathlib import Path
import numpy as np
import pandas as pd


IMAGE_SIDE = 28
N_PIXELS = IMAGE_SIDE * IMAGE_SIDE


def _first_line_has_header(path):
    """
    Detecta si el CSV tiene header.
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    values = first_line.split(",")

    for value in values:
        try:
            float(value)
        except ValueError:
            return True

    return False


def load_fashion_mnist_subset(path):
    """
    Carga el dataset y devuelve X e y.

    X contiene las imagenes aplanadas. shape (n_muestras, 784)
    y contiene las etiquetas. shape (n_muestras,)
    Carga el dataset fashion_mnist_subset.csv.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    has_header = _first_line_has_header(path)
    header = 0 if has_header else None

    df = pd.read_csv(path, header=header)

    # Por si el CSV llega a tener alguna columna vacia extra por error.
    df = df.dropna(axis=1, how="all")

    label_col = None

    if has_header:
        columns_lower = {str(col).strip().lower(): col for col in df.columns}

        for possible_name in ["label", "labels", "class", "target", "y"]:
            if possible_name in columns_lower:
                label_col = columns_lower[possible_name]
                break

    if label_col is not None:
        y = df[label_col].to_numpy(dtype=int)
        X = df.drop(columns=[label_col]).to_numpy(dtype=np.float32)

    elif df.shape[1] == N_PIXELS + 1:
        # Caso: primera columna = etiqueta, resto = pixeles.
        y = df.iloc[:, 0].to_numpy(dtype=int)
        X = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    elif df.shape[1] == N_PIXELS:
        # Caso raro: no hay etiquetas.
        # La consigna dice que si hay etiquetas, asi que esto no deberia pasar.
        y = None
        X = df.to_numpy(dtype=np.float32)

    else:
        raise ValueError(
            f"Formato inesperado. El CSV tiene {df.shape[1]} columnas. "
            f"Se esperaban 784 columnas de pixeles o 785 incluyendo etiqueta."
        )

    if X.shape[1] != N_PIXELS:
        raise ValueError(
            f"Las imágenes deberían tener {N_PIXELS} pixeles, pero X tiene {X.shape[1]} columnas."
        )

    return X, y


def class_distribution(y):
    """
    Calcula cantidad y proporcion de muestras por clase.
    """
    values, counts = np.unique(y, return_counts=True)

    dist = pd.DataFrame({
        "class": values,
        "count": counts,
        "proportion": counts / counts.sum()
    })

    return dist


def stratified_train_eval_split(X, y, test_size=0.2, random_state=42):
    """
    Divide los datos en train y evaluacion de forma estratificada, manteniendo la proporcion de clases.
    Devuelve X_train, X_eval, y_train, y_eval, train_indices, eval_indices.
    """
    if y is None:
        raise ValueError("No se puede hacer split estratificado si y es None.")

    if not (0 < test_size < 1):
        raise ValueError("test_size debe estar entre 0 y 1.")

    rng = np.random.default_rng(random_state)

    train_indices = []
    eval_indices = []

    for label in np.unique(y):
        class_indices = np.where(y == label)[0]
        class_indices = rng.permutation(class_indices)

        n_eval = int(round(test_size * len(class_indices)))

        eval_indices.extend(class_indices[:n_eval])
        train_indices.extend(class_indices[n_eval:])

    train_indices = rng.permutation(np.array(train_indices))
    eval_indices = rng.permutation(np.array(eval_indices))

    X_train = X[train_indices]
    X_eval = X[eval_indices]
    y_train = y[train_indices]
    y_eval = y[eval_indices]

    return X_train, X_eval, y_train, y_eval, train_indices, eval_indices