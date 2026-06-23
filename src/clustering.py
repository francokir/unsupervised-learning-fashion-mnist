import numpy as np
import pandas as pd


def stratified_sample_indices(y, n_samples=3000, random_state=42):
    """
    Toma una muestra estratificada de indices. Hay 10 clases y se piden 3000 muestras, entonces se toman aproximadamente 300 por clase.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    classes = np.unique(y)
    n_classes = len(classes)

    base_per_class = n_samples // n_classes
    remainder = n_samples % n_classes

    selected_indices = []

    for i, cls in enumerate(classes):
        cls_indices = np.where(y == cls)[0]
        cls_indices = rng.permutation(cls_indices)

        n_cls = base_per_class + (1 if i < remainder else 0)

        if n_cls > len(cls_indices):
            raise ValueError(
                f"No hay suficientes muestras de la clase {cls}. "
                f"Se pidieron {n_cls}, pero hay {len(cls_indices)}."
            )

        selected_indices.extend(cls_indices[:n_cls])

    selected_indices = np.array(selected_indices)
    selected_indices = rng.permutation(selected_indices)

    return selected_indices


def standardize_features(X, eps=1e-8):
    """
    Estandariza features para clustering.

    Esto es util porque k-Means, GMM y t-SNE dependen de distancias
    o escalas relativas entre features.
    """
    X = np.asarray(X, dtype=np.float64)

    mean = X.mean(axis=0)
    std = X.std(axis=0)

    std = np.where(std < eps, 1.0, std)

    X_std = (X - mean) / std

    return X_std, mean, std


def squared_euclidean_distances(X, C):
    """
    Calcula distancias euclideas cuadradas entre puntos y centroides.

    Devuelve matriz de shape (n_muestras, n_centroides).
    """
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)

    X_norm = np.sum(X ** 2, axis=1, keepdims=True)
    C_norm = np.sum(C ** 2, axis=1, keepdims=True).T

    distances = X_norm + C_norm - 2 * X @ C.T
    distances = np.maximum(distances, 0.0)

    return distances


def kmeans_plus_plus_init(X, n_clusters, random_state=42):
    """
    Inicializa centroides usando k-Means++.
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(random_state)

    n_samples = X.shape[0]

    centroids = np.empty((n_clusters, X.shape[1]), dtype=np.float64)

    first_idx = rng.integers(0, n_samples)
    centroids[0] = X[first_idx]

    min_dist_sq = squared_euclidean_distances(X, centroids[0:1]).reshape(-1)

    for k in range(1, n_clusters):
        total_dist = min_dist_sq.sum()

        if total_dist <= 0:
            next_idx = rng.integers(0, n_samples)
        else:
            probabilities = min_dist_sq / total_dist
            next_idx = rng.choice(n_samples, p=probabilities)

        centroids[k] = X[next_idx]

        new_dist_sq = squared_euclidean_distances(X, centroids[k:k+1]).reshape(-1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)

    return centroids


def fit_kmeans(
    X,
    n_clusters,
    max_iter=100,
    tol=1e-4,
    n_init=5,
    random_state=42
):
    """
    implementecion de k-Means.

    Devuelve un diccionario con:
    - centroids
    - labels
    - inertia
    - n_iter
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(random_state)

    best_model = None
    best_inertia = np.inf

    for init_id in range(n_init):
        seed = int(rng.integers(0, 1_000_000))
        centroids = kmeans_plus_plus_init(X, n_clusters, random_state=seed)

        previous_inertia = np.inf

        for iteration in range(max_iter):
            distances = squared_euclidean_distances(X, centroids)
            labels = np.argmin(distances, axis=1)

            inertia = np.sum(distances[np.arange(X.shape[0]), labels])

            new_centroids = centroids.copy()

            for k in range(n_clusters):
                cluster_points = X[labels == k]

                if len(cluster_points) == 0:
                    # Si un cluster queda vacio, lo reinicializamos usando
                    # un punto aleatorio del dataset.
                    random_idx = rng.integers(0, X.shape[0])
                    new_centroids[k] = X[random_idx]
                else:
                    new_centroids[k] = cluster_points.mean(axis=0)

            centroid_shift = np.linalg.norm(new_centroids - centroids)

            centroids = new_centroids

            if abs(previous_inertia - inertia) < tol or centroid_shift < tol:
                break

            previous_inertia = inertia

        distances = squared_euclidean_distances(X, centroids)
        labels = np.argmin(distances, axis=1)
        inertia = np.sum(distances[np.arange(X.shape[0]), labels])

        if inertia < best_inertia:
            best_inertia = inertia
            best_model = {
                "centroids": centroids,
                "labels": labels,
                "inertia": inertia,
                "n_iter": iteration + 1
            }

    return best_model


def logsumexp(A, axis=1):
    """
    Calcula log(sum(exp(A))) de forma estable, va a servir para calcular log-likelihood en GMM.
    """
    A = np.asarray(A, dtype=np.float64)

    max_A = np.max(A, axis=axis, keepdims=True)
    stable = A - max_A

    result = max_A + np.log(np.sum(np.exp(stable), axis=axis, keepdims=True))

    return np.squeeze(result, axis=axis)


def log_gaussian_diag(X, means, variances):
    """
    Calcula log densidades de gaussianas con covarianza diagonal.

    X: shape (n_samples, n_features)
    means: shape (n_clusters, n_features)
    variances: shape (n_clusters, n_features)

    Devuelve:
    - log_probs: shape (n_samples, n_clusters)
    """
    X = np.asarray(X, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)

    n_features = X.shape[1]

    diff = X[:, None, :] - means[None, :, :]

    log_det = np.sum(np.log(variances), axis=1)
    mahalanobis = np.sum((diff ** 2) / variances[None, :, :], axis=2)

    log_probs = -0.5 * (
        n_features * np.log(2 * np.pi)
        + log_det[None, :]
        + mahalanobis
    )

    return log_probs


def _initialize_gmm_from_kmeans(X, n_clusters, random_state=42, reg_covar=1e-6):
    """
    Inicializa un GMM usando etiquetas de k-Means.
    """
    X = np.asarray(X, dtype=np.float64)

    km = fit_kmeans(
        X,
        n_clusters=n_clusters,
        max_iter=30,
        n_init=1,
        random_state=random_state
    )

    labels = km["labels"]

    n_samples, n_features = X.shape

    weights = np.zeros(n_clusters)
    means = np.zeros((n_clusters, n_features))
    variances = np.zeros((n_clusters, n_features))

    global_var = X.var(axis=0) + reg_covar
    rng = np.random.default_rng(random_state)

    for k in range(n_clusters):
        points = X[labels == k]

        if len(points) == 0:
            random_idx = rng.integers(0, n_samples)
            means[k] = X[random_idx]
            variances[k] = global_var
            weights[k] = 1.0 / n_clusters
        else:
            means[k] = points.mean(axis=0)
            variances[k] = points.var(axis=0) + reg_covar
            weights[k] = len(points) / n_samples

    weights = weights / weights.sum()

    return weights, means, variances


def fit_gmm_diag(
    X,
    n_clusters,
    max_iter=80,
    tol=1e-4,
    n_init=3,
    reg_covar=1e-6,
    random_state=42
):
    """
    implementacion  de GMM con covarianza diagonal usando EM.

    Se usa covarianza diagonal por estabilidad y costo computacional,
    dado que los datos latentes pueden tener muchas dimensiones.

    Devuelve un diccionario con:
    - weights
    - means
    - variances
    - responsibilities
    - labels
    - log_likelihood
    - n_iter
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(random_state)

    n_samples = X.shape[0]

    best_model = None
    best_log_likelihood = -np.inf

    for init_id in range(n_init):
        seed = int(rng.integers(0, 1_000_000))

        weights, means, variances = _initialize_gmm_from_kmeans(
            X,
            n_clusters=n_clusters,
            random_state=seed,
            reg_covar=reg_covar
        )

        previous_log_likelihood = -np.inf

        for iteration in range(max_iter):
            # E-step
            log_prob = log_gaussian_diag(X, means, variances)
            log_prob_weighted = log_prob + np.log(weights[None, :] + 1e-12)

            log_norm = logsumexp(log_prob_weighted, axis=1)
            log_likelihood = np.sum(log_norm)

            responsibilities = np.exp(log_prob_weighted - log_norm[:, None])

            # M-step
            Nk = responsibilities.sum(axis=0) + 1e-12

            weights = Nk / n_samples
            means = (responsibilities.T @ X) / Nk[:, None]

            diff = X[:, None, :] - means[None, :, :]
            variances = (
                responsibilities[:, :, None] * diff ** 2
            ).sum(axis=0) / Nk[:, None]

            variances = variances + reg_covar

            improvement = log_likelihood - previous_log_likelihood

            if abs(improvement) < tol * max(1.0, abs(previous_log_likelihood)):
                break

            previous_log_likelihood = log_likelihood

        labels = np.argmax(responsibilities, axis=1)

        if log_likelihood > best_log_likelihood:
            best_log_likelihood = log_likelihood

            best_model = {
                "weights": weights,
                "means": means,
                "variances": variances,
                "responsibilities": responsibilities,
                "labels": labels,
                "log_likelihood": log_likelihood,
                "n_iter": iteration + 1
            }

    return best_model


def pairwise_distances(X):
    """
    Calcula la matriz de distancias entre todos los pares de puntos. Se usa para Silhouette Score.
    """
    X = np.asarray(X, dtype=np.float64)

    dist_sq = squared_euclidean_distances(X, X)
    distances = np.sqrt(np.maximum(dist_sq, 0.0))

    return distances


def silhouette_score_from_distances(distance_matrix, labels):
    """
    Calcula Silhouette Score usando una matriz de distancias.

    Para cada punto:
    - a(i): distancia media a puntos de su propio cluster.
    - b(i): menor distancia media a puntos de otro cluster.
    - s(i) = (b(i) - a(i)) / max(a(i), b(i)).
    """
    D = np.asarray(distance_matrix, dtype=np.float64)
    labels = np.asarray(labels)

    unique_labels = np.unique(labels)

    n_samples = len(labels)
    silhouette_values = np.zeros(n_samples)

    for i in range(n_samples):
        own_label = labels[i]
        own_mask = labels == own_label

        own_cluster_size = own_mask.sum()

        if own_cluster_size <= 1:
            silhouette_values[i] = 0.0
            continue

        # Excluimos el propio punto.
        a_i = D[i, own_mask].sum() / (own_cluster_size - 1)

        b_i = np.inf

        for other_label in unique_labels:
            if other_label == own_label:
                continue

            other_mask = labels == other_label
            mean_distance = D[i, other_mask].mean()

            if mean_distance < b_i:
                b_i = mean_distance

        silhouette_values[i] = (b_i - a_i) / max(a_i, b_i)

    return silhouette_values.mean()


def run_clustering_experiments(
    X,
    k_values,
    algorithms=("kmeans", "gmm"),
    random_state=42,
    verbose=True
):
    """
    Corre k-Means y/o GMM para varios valores de K.

    Devuelve:
    - results_df: tabla con metricas.
    - models: diccionario con modelos entrenados.
    """
    X = np.asarray(X, dtype=np.float64)

    distance_matrix = pairwise_distances(X)

    results = []
    models = {}

    for K in k_values:
        if "kmeans" in algorithms:
            if verbose:
                print(f"Entrenando k-Means con K={K}...")

            km = fit_kmeans(
                X,
                n_clusters=K,
                max_iter=100,
                n_init=30,
                random_state=random_state + K
            )

            km_silhouette = silhouette_score_from_distances(
                distance_matrix,
                km["labels"]
            )

            results.append({
                "algorithm": "kmeans",
                "K": K,
                "objective": km["inertia"] / X.shape[0],
                "silhouette": km_silhouette,
                "n_iter": km["n_iter"]
            })

            models[("kmeans", K)] = km

        if "gmm" in algorithms:
            if verbose:
                print(f"Entrenando GMM diagonal con K={K}...")

            gmm = fit_gmm_diag(
                X,
                n_clusters=K,
                max_iter=80,
                n_init=3,
                reg_covar=1e-6,
                random_state=random_state + 1000 + K
            )

            gmm_silhouette = silhouette_score_from_distances(
                distance_matrix,
                gmm["labels"]
            )

            results.append({
                "algorithm": "gmm_diag",
                "K": K,
                "objective": -gmm["log_likelihood"] / X.shape[0],
                "silhouette": gmm_silhouette,
                "n_iter": gmm["n_iter"]
            })

            models[("gmm_diag", K)] = gmm

    results_df = pd.DataFrame(results)

    return results_df, models


def add_marginal_gains(results_df):
    """
    Agrega ganancia marginal y ganancia marginal relativa a la tabla de resultados.

    Como objective se define como una cantidad a minimizar:
    - k-Means: inercia promedio.
    - GMM: negative log-likelihood promedio.

    La ganancia marginal es:
    objective(K-1) - objective(K)
    """
    df = results_df.copy()
    df = df.sort_values(["representation", "algorithm", "K"])

    df["marginal_gain"] = np.nan
    df["relative_marginal_gain"] = np.nan

    group_cols = ["representation", "algorithm"]

    for _, idx in df.groupby(group_cols).groups.items():
        idx = list(idx)
        group = df.loc[idx].sort_values("K")

        previous_objective = group["objective"].shift(1)
        gain = previous_objective - group["objective"]

        relative_gain = gain / previous_objective

        df.loc[group.index, "marginal_gain"] = gain
        df.loc[group.index, "relative_marginal_gain"] = relative_gain

    return df.sort_values(["representation", "algorithm", "K"])


def cluster_class_table(labels, y_true, class_names=None):
    """
    Arma una tabla de clases reales dentro de cada cluster.
    """
    labels = np.asarray(labels)
    y_true = np.asarray(y_true)

    df = pd.DataFrame({
        "cluster": labels,
        "class": y_true
    })

    counts = pd.crosstab(df["cluster"], df["class"])

    if class_names is not None:
        counts = counts.rename(columns=class_names)

    summary = counts.copy()

    summary["total"] = counts.sum(axis=1)
    summary["dominant_class"] = counts.idxmax(axis=1)
    summary["dominant_count"] = counts.max(axis=1)
    summary["purity"] = summary["dominant_count"] / summary["total"]

    return summary


def cluster_class_proportions(labels, y_true, class_names=None):
    """
    Arma una tabla de proporciones de clases por cluster.
    """
    labels = np.asarray(labels)
    y_true = np.asarray(y_true)

    df = pd.DataFrame({
        "cluster": labels,
        "class": y_true
    })

    counts = pd.crosstab(df["cluster"], df["class"])

    proportions = counts.div(counts.sum(axis=1), axis=0)

    if class_names is not None:
        proportions = proportions.rename(columns=class_names)

    return proportions


def clustering_purity(labels, y_true):
    """
    Calcula la pureza global del clustering.
    Para cada cluster toma la clase mayoritaria y suma esos aciertos.
    """
    labels = np.asarray(labels)
    y_true = np.asarray(y_true)

    total_correct = 0

    for cluster in np.unique(labels):
        mask = labels == cluster
        classes, counts = np.unique(y_true[mask], return_counts=True)
        total_correct += counts.max()

    return total_correct / len(labels)