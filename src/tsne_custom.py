import numpy as np


def squared_pairwise_distances(X):
    """
    Calcula distancias euclideas cuadradas entre todos los pares de puntos.
    """
    X = np.asarray(X, dtype=np.float64)

    sum_X = np.sum(X ** 2, axis=1)

    distances = (
        sum_X[:, None]
        + sum_X[None, :]
        - 2 * X @ X.T
    )

    distances = np.maximum(distances, 0.0)

    return distances


def hbeta(distances, beta):
    """
    Calcula entropia y probabilidades condicionales para un punto.
    """
    P = np.exp(-distances * beta)
    sum_P = np.sum(P)

    if sum_P <= 1e-12:
        P = np.ones_like(distances) / len(distances)
        H = np.log(len(distances))
        return H, P

    H = np.log(sum_P) + beta * np.sum(distances * P) / sum_P
    P = P / sum_P

    return H, P


def compute_joint_probabilities(
    X,
    perplexity=30.0,
    tol=1e-5,
    max_iter=50,
    verbose=True
):
    """
    Calcula la matriz P de probabilidades conjuntas de t-SNE.
    Para cada punto, se hace una busqueda binaria para ajustar la varianza de la distribucion gaussiana y alcanzar la perplexity deseada.
    """
    X = np.asarray(X, dtype=np.float64)

    n_samples = X.shape[0]

    if perplexity >= n_samples:
        raise ValueError("La perplexity debe ser menor que la cantidad de muestras.")

    distances = squared_pairwise_distances(X)

    P_conditional = np.zeros((n_samples, n_samples), dtype=np.float64)

    target_entropy = np.log(perplexity)

    # Ajusta beta con busqueda binaria para alcanzar la perplexity.
    for i in range(n_samples):
        if verbose and i % 500 == 0:
            print(f"Calculando probabilidades t-SNE: punto {i}/{n_samples}")

        beta = 1.0
        beta_min = -np.inf
        beta_max = np.inf

        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False

        Di = distances[i, mask]

        H, this_P = hbeta(Di, beta)

        H_diff = H - target_entropy
        tries = 0

        while abs(H_diff) > tol and tries < max_iter:
            if H_diff > 0:
                beta_min = beta

                if np.isinf(beta_max):
                    beta *= 2.0
                else:
                    beta = (beta + beta_max) / 2.0
            else:
                beta_max = beta

                if np.isinf(beta_min):
                    beta /= 2.0
                else:
                    beta = (beta + beta_min) / 2.0

            H, this_P = hbeta(Di, beta)
            H_diff = H - target_entropy
            tries += 1

        P_conditional[i, mask] = this_P

    # Simetrizamos.
    P = P_conditional + P_conditional.T
    P = P / P.sum()

    P = np.maximum(P, 1e-12)

    return P


def fit_tsne(
    X,
    n_components=2,
    perplexity=30.0,
    n_iter=750,
    learning_rate=200.0,
    early_exaggeration=12.0,
    early_exaggeration_iter=250,
    random_state=42,
    verbose=True
):
    """
    Aplica t-SNE y devuelve un embedding de baja dimension.
    """
    X = np.asarray(X, dtype=np.float64)

    n_samples = X.shape[0]

    rng = np.random.default_rng(random_state)

    P = compute_joint_probabilities(
        X,
        perplexity=perplexity,
        verbose=verbose
    )

    Y = rng.normal(
        loc=0.0,
        scale=1e-4,
        size=(n_samples, n_components)
    )

    update = np.zeros_like(Y)

    for iteration in range(n_iter):
        sum_Y = np.sum(Y ** 2, axis=1)

        distances = (
            sum_Y[:, None]
            + sum_Y[None, :]
            - 2 * Y @ Y.T
        )

        distances = np.maximum(distances, 0.0)

        numerator = 1.0 / (1.0 + distances)
        np.fill_diagonal(numerator, 0.0)

        Q = numerator / np.sum(numerator)
        Q = np.maximum(Q, 1e-12)

        if iteration < early_exaggeration_iter:
            P_used = P * early_exaggeration
            momentum = 0.5
        else:
            P_used = P
            momentum = 0.8

        M = (P_used - Q) * numerator

        gradient = 4.0 * (
            np.sum(M, axis=1)[:, None] * Y
            - M @ Y
        )

        update = momentum * update - learning_rate * gradient
        Y = Y + update

        # Centramos para evitar desplazamientos arbitrarios.
        Y = Y - Y.mean(axis=0)

        if verbose and (iteration + 1) % 50 == 0:
            cost = np.sum(P * np.log(P / Q))
            print(f"Iteración {iteration + 1}/{n_iter} | KL: {cost:.4f}")

    return Y