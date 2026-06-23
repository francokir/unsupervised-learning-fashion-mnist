import math
import numpy as np
import matplotlib.pyplot as plt


FASHION_MNIST_CLASS_NAMES = {
    0: "Remera/top",
    1: "Pantalón",
    2: "Pullover",
    3: "Vestido",
    4: "Abrigo",
    5: "Sandalia",
    6: "Camisa",
    7: "Zapatilla",
    8: "Bolso",
    9: "Bota"
}


def label_to_name(label, class_names=None):
    """
    Convierte una etiqueta numerica a nombre legible.
    """
    if class_names is None:
        class_names = FASHION_MNIST_CLASS_NAMES

    return class_names.get(int(label), str(label))


def reshape_images(X):
    """
    Convierte imagenes aplanadas de shape (n, 784)
    a imagenes de shape (n, 28, 28).
    """
    X = np.asarray(X)

    if X.ndim == 3:
        return X

    if X.ndim == 2 and X.shape[1] == 28 * 28:
        return X.reshape(-1, 28, 28)

    raise ValueError(
        f"Formato invalido para imagenes. Se recibio shape {X.shape}."
    )


def plot_images(
    X,
    y=None,
    indices=None,
    n=15,
    n_cols=5,
    random_state=42,
    class_names=None,
    title=None,
    figsize=None,
    cmap="gray"
):
    """
    Grafica un numero arbitrario de imagenes.

    Puede usarse para:
    - imagenes aleatorias;
    - imagenes especificas mediante indices;
    - imagenes con etiquetas;
    - futuras comparaciones con reconstrucciones.
    """
    images = reshape_images(X)
    total_images = images.shape[0]

    rng = np.random.default_rng(random_state)

    if indices is None:
        n = min(n, total_images)
        indices = rng.choice(total_images, size=n, replace=False)
    else:
        indices = np.asarray(indices)
        n = len(indices)

    n_rows = math.ceil(n / n_cols)

    if figsize is None:
        figsize = (2.2 * n_cols, 2.5 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for plot_idx, img_idx in enumerate(indices):
        ax = axes[plot_idx]
        img = images[img_idx]

        ax.imshow(img, cmap=cmap)
        ax.axis("off")

        if y is not None:
            ax.set_title(label_to_name(y[img_idx], class_names), fontsize=9)

    if title is not None:
        fig.suptitle(title, fontsize=14)

    fig.tight_layout()

    return fig, axes


def plot_class_distribution(y, class_names=None, title="Distribución de clases"):
    """
    Grafica la cantidad de muestras por clase.
    """
    values, counts = np.unique(y, return_counts=True)

    labels = [label_to_name(value, class_names) for value in values]

    fig, ax = plt.subplots(figsize=(10, 4))

    x_pos = np.arange(len(values))
    ax.bar(x_pos, counts)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=45, ha="right")

    ax.set_xlabel("Clase")
    ax.set_ylabel("Cantidad de muestras")
    ax.set_title(title)

    fig.tight_layout()

    return fig, ax


def plot_samples_by_class(
    X,
    y,
    classes=None,
    n_per_class=5,
    random_state=42,
    class_names=None,
    title="Muestras agrupadas por clase",
    cmap="gray"
):
    """
    Grafica muestras agrupadas por clase.
    Cada fila corresponde a una clase.
    """
    images = reshape_images(X)
    rng = np.random.default_rng(random_state)

    if classes is None:
        classes = np.unique(y)[:5]

    classes = list(classes)

    fig, axes = plt.subplots(
        len(classes),
        n_per_class,
        figsize=(2.2 * n_per_class, 2.3 * len(classes))
    )

    if len(classes) == 1:
        axes = np.array([axes])

    for row, label in enumerate(classes):
        class_indices = np.where(y == label)[0]

        selected = rng.choice(
            class_indices,
            size=min(n_per_class, len(class_indices)),
            replace=False
        )

        for col in range(n_per_class):
            ax = axes[row, col]
            ax.axis("off")

            if col < len(selected):
                img_idx = selected[col]
                ax.imshow(images[img_idx], cmap=cmap)

            if col == 0:
                ax.set_ylabel(
                    label_to_name(label, class_names),
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=10,
                    labelpad=45
                )

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    return fig, axes

def plot_explained_variance(
    cumulative_variance,
    threshold=0.90,
    n_components=None,
    title="Varianza explicada acumulada por PCA"
):
    """
    Grafica la varianza explicada acumulada en funcion del numero de componentes.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(1, len(cumulative_variance) + 1)

    ax.plot(x, cumulative_variance)
    ax.axhline(threshold, linestyle="--", label=f"{int(threshold * 100)}% de varianza")

    if n_components is not None:
        ax.axvline(
            n_components,
            linestyle="--",
            label=f"K = {n_components}"
        )

    ax.set_xlabel("Número de componentes")
    ax.set_ylabel("Varianza explicada acumulada")
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig, ax


def plot_reconstruction_comparison(
    image_groups,
    row_labels,
    n_images=None,
    title=None,
    cmap="gray",
    pixel_min=0,
    pixel_max=1,
    figsize=None
):
    """
    Grafica una comparacion entre grupos de imagenes.

    Ejemplo:
    image_groups = [originales, reconstrucciones_pca, reconstrucciones_ae]
    row_labels = ["Original", "PCA", "AE"]

    Cada fila es un metodo distinto.
    Cada columna es una misma imagen.
    """
    if len(image_groups) != len(row_labels):
        raise ValueError("image_groups y row_labels deben tener la misma longitud.")

    processed_groups = []

    for group in image_groups:
        group = np.asarray(group)

        if group.ndim == 2 and group.shape[1] == 28 * 28:
            group = group.reshape(-1, 28, 28)
        elif group.ndim != 3:
            raise ValueError(f"Formato inválido para imágenes: {group.shape}")

        processed_groups.append(group)

    if n_images is None:
        n_images = min(group.shape[0] for group in processed_groups)

    n_rows = len(processed_groups)

    if figsize is None:
        figsize = (2.0 * n_images, 2.2 * n_rows)

    fig, axes = plt.subplots(n_rows, n_images, figsize=figsize)

    if n_rows == 1:
        axes = np.array([axes])

    if n_images == 1:
        axes = axes.reshape(n_rows, 1)

    for row in range(n_rows):
        for col in range(n_images):
            ax = axes[row, col]
            ax.imshow(
                processed_groups[row][col],
                cmap=cmap,
                vmin=pixel_min,
                vmax=pixel_max
            )
            ax.axis("off")

            if col == 0:
                ax.set_ylabel(
                    row_labels[row],
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=11,
                    labelpad=50
                )

    if title is not None:
        fig.suptitle(title, fontsize=14)

    fig.tight_layout()

    return fig, axes


def plot_training_history(history, title="Curva de entrenamiento"):
    """
    Grafica loss de entrenamiento y validacion.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(history["train_loss"], label="Train loss")
    ax.plot(history["val_loss"], label="Validation loss")

    ax.set_xlabel("Época")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig, ax

def plot_clustering_metrics(
    results_df,
    representation,
    algorithm,
    title=None
):
    """
    Grafica ganancia marginal relativa y Silhouette Score en funcion de K.
    """
    subset = results_df[
        (results_df["representation"] == representation)
        & (results_df["algorithm"] == algorithm)
    ].sort_values("K")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(
        subset["K"],
        subset["relative_marginal_gain"],
        marker="o"
    )
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Ganancia marginal relativa")
    axes[0].set_title("Ganancias decrecientes")
    axes[0].grid(True)

    axes[1].plot(
        subset["K"],
        subset["silhouette"],
        marker="o"
    )
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Score")
    axes[1].grid(True)

    if title is None:
        title = f"{algorithm} sobre espacio latente {representation}"

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    return fig, axes


def plot_tsne_clusters(
    Y,
    labels,
    title="Visualización t-SNE",
    label_name="Cluster",
    figsize=(8, 6)
):
    """
    Grafica embedding 2D coloreado por etiquetas.
    """
    Y = np.asarray(Y)
    labels = np.asarray(labels)

    fig, ax = plt.subplots(figsize=figsize)

    scatter = ax.scatter(
        Y[:, 0],
        Y[:, 1],
        c=labels,
        s=8,
        alpha=0.8,
        cmap="tab20"
    )

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(title)
    ax.grid(True)

    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label(label_name)

    fig.tight_layout()

    return fig, ax


def plot_cluster_class_heatmap(
    proportions_table,
    title="Distribución de clases por cluster",
    figsize=(10, 6)
):
    """
    Grafica una matriz cluster vs clase usando proporciones por fila.
    """
    data = proportions_table.to_numpy()

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(data, aspect="auto")

    ax.set_xticks(np.arange(proportions_table.shape[1]))
    ax.set_xticklabels(proportions_table.columns, rotation=45, ha="right")

    ax.set_yticks(np.arange(proportions_table.shape[0]))
    ax.set_yticklabels(proportions_table.index)

    ax.set_xlabel("Clase real")
    ax.set_ylabel("Cluster")
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Proporción dentro del cluster")

    fig.tight_layout()

    return fig, ax