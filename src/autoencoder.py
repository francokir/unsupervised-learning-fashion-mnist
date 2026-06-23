# src/autoencoder.py

import random
import numpy as np
import torch

from torch import nn
from torch.utils.data import TensorDataset, DataLoader


def set_seed(seed=42):
    """
    Fija semillas para reproducibilidad de resultados.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Autoencoder(nn.Module):
    """
    Autoencoder deterministico para imagenes aplanadas.
    Comprime la imagen en un espacio latente y luego la reconstruye.

    Entrada: vector de 784 pixeles normalizados entre 0 y 1.
    Latente: vector de dimension latent_dim.
    Salida: reconstruccion de 784 pixeles entre 0 y 1.
    """
    def __init__(self, input_dim=784, latent_dim=32, hidden_dims=(256, 128)):
        super().__init__()

        h1, h2 = hidden_dims

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x):
        """Obtiene la representacion latente."""
        return self.encoder(x)

    def decode(self, z):
        """Reconstruye la imagen a partir de la representacion latente."""
        return self.decoder(z)

    def forward(self, x):
        """Devuelve la reconstruccion y la representacion latente."""
        z = self.encode(x)
        reconstruction = self.decode(z)
        return reconstruction, z


def get_device():
    """
    Usa GPU si esta disponible si no CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloader(X, batch_size=256, shuffle=True):
    """
    Crea un DataLoader a partir de una matriz.
    """
    X_tensor = torch.tensor(X, dtype=torch.float32)
    dataset = TensorDataset(X_tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )


def train_autoencoder(
    model,
    X_train,
    X_val,
    epochs=40,
    batch_size=256,
    lr=1e-3,
    device=None,
    verbose=True
):
    """
    Entrena un Autoencoder deterministico, minimizando el error de reconstruccion.
    X_train y X_val deberian estar normalizados entre 0 y 1.
    """
    if device is None:
        device = get_device()

    model = model.to(device)

    train_loader = make_dataloader(X_train, batch_size=batch_size, shuffle=True)
    val_loader = make_dataloader(X_val, batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):
        model.train()

        train_loss_sum = 0.0
        train_n = 0

        for batch in train_loader:
            x = batch[0].to(device)

            optimizer.zero_grad()

            reconstruction, _ = model(x)
            loss = criterion(reconstruction, x)

            loss.backward()
            optimizer.step()

            batch_size_actual = x.shape[0]
            train_loss_sum += loss.item() * batch_size_actual
            train_n += batch_size_actual

        train_loss = train_loss_sum / train_n

        model.eval()

        val_loss_sum = 0.0
        val_n = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)

                reconstruction, _ = model(x)
                loss = criterion(reconstruction, x)

                batch_size_actual = x.shape[0]
                val_loss_sum += loss.item() * batch_size_actual
                val_n += batch_size_actual

        val_loss = val_loss_sum / val_n

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if verbose:
            print(
                f"Epoch {epoch + 1:03d}/{epochs} | "
                f"train loss: {train_loss:.6f} | "
                f"val loss: {val_loss:.6f}"
            )

    return history


def reconstruct_autoencoder(model, X, batch_size=256, device=None):
    """
    Reconstruye imagenes usando el Autoencoder.
    Nuevamente:
    - X debe estar normalizado entre 0 y 1.
    - Devuelve reconstrucciones tambien entre 0 y 1.
    """
    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()

    loader = make_dataloader(X, batch_size=batch_size, shuffle=False)

    reconstructions = []

    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            reconstruction, _ = model(x)
            reconstructions.append(reconstruction.cpu().numpy())

    return np.vstack(reconstructions)


def encode_autoencoder(model, X, batch_size=256, device=None):
    """
    Obtiene los vectores latentes del Autoencoder.
    Devuelve matriz de embeddings de shape (n_muestras, latent_dim).
    """
    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()

    loader = make_dataloader(X, batch_size=batch_size, shuffle=False)

    embeddings = []

    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            z = model.encode(x)
            embeddings.append(z.cpu().numpy())

    return np.vstack(embeddings)