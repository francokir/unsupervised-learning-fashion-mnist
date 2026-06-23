import numpy as np


def fit_standardizer(X, eps=1e-8):
    """
    Calcula la media y el desvio de cada feature usando los datos de train.
    """
    X = np.asarray(X, dtype=np.float32)

    mean = X.mean(axis=0)
    std = X.std(axis=0)

    # Si algun pixel tiene desvio cero, no se puede dividir por cero.
    # En ese caso usamos std = 1, lo cual deja esa columna centrada pero no escalada.
    std = np.where(std < eps, 1.0, std)

    return mean, std


def transform_standardizer(X, mean, std):
    """
    Aplica la estandarizacion aprendida.
    """
    X = np.asarray(X, dtype=np.float32)
    return (X - mean) / std


def inverse_standardizer(X_std, mean, std):
    """
    Vuelve de la escala estandarizada a la escala original
    """
    X_std = np.asarray(X_std, dtype=np.float32)
    return X_std * std + mean


def fit_pca(X, eps=1e-12):
    """
    Ajusta PCA usando descomposicion en autovalores de la matriz de covarianza. X tiene que estar previamente estandarizado y el PCA se ajusta solamente con entrenamiento.
    """
    X = np.asarray(X, dtype=np.float32)

    # Aunque X ya esta estandarizado, guardamos esta media por prolijidad.
    # En entrenamiento deberia ser practicamente cero.
    pca_mean = X.mean(axis=0)
    X_centered = X - pca_mean

    n_samples = X_centered.shape[0]

    # Matriz de covarianza: shape (784, 784)
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

    # Como la covarianza es simetrica, usamos eigh.
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # eigh devuelve de menor a mayor. Ordenamos de mayor a menor.
    sorted_idx = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors = eigenvectors[:, sorted_idx]

    # Por errores numericos puede aparecer algun autovalor negativo muy pequeño.
    eigenvalues = np.maximum(eigenvalues, 0)

    total_variance = eigenvalues.sum()

    if total_variance < eps:
        raise ValueError("La varianza total es casi cero. No se puede aplicar PCA.")

    explained_variance_ratio = eigenvalues / total_variance
    cumulative_explained_variance = np.cumsum(explained_variance_ratio)

    # components queda con shape (n_componentes, n_features)
    components = eigenvectors.T

    return {
        "mean": pca_mean,
        "components": components,
        "eigenvalues": eigenvalues,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_explained_variance": cumulative_explained_variance
    }


def n_components_for_variance(explained_variance_ratio, threshold=0.90):
    """
    Devuelve la minima cantidad de componentes necesarias para explicar
    al menos threshold de la varianza.
    """
    cumulative = np.cumsum(explained_variance_ratio)
    return int(np.searchsorted(cumulative, threshold) + 1)


def pca_transform(X, pca_model, n_components):
    """
    Proyecta los datos al espacio de las primeras n_components componentes principales.
    """
    X = np.asarray(X, dtype=np.float32)

    components = pca_model["components"][:n_components]
    mean = pca_model["mean"]

    X_centered = X - mean

    return X_centered @ components.T


def pca_inverse_transform(Z, pca_model, n_components):
    """
    Reconstruye los datos desde el espacio latente de PCA.
    """
    Z = np.asarray(Z, dtype=np.float32)

    components = pca_model["components"][:n_components]
    mean = pca_model["mean"]

    return Z @ components + mean


def reconstruct_pca_original_scale(X_original, standardizer, pca_model, n_components):
    """
    Reconstruye imagenes usando PCA y vuelve a la escala original de pixeles, en este caso [0, 1].
    """
    mean, std = standardizer

    X_std = transform_standardizer(X_original, mean, std)
    Z = pca_transform(X_std, pca_model, n_components)
    X_reconstructed_std = pca_inverse_transform(Z, pca_model, n_components)
    X_reconstructed = inverse_standardizer(X_reconstructed_std, mean, std)

    # En este dataset los pixeles estan normalizados entre 0 y 1.
    X_reconstructed = np.clip(X_reconstructed, 0, 1)

    return X_reconstructed