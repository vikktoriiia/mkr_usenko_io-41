import numpy as np
LAYERS = (2, 4, 4, 8, 6, 4, 1)
def chromosome_size(layers):
    return sum(
        (a + 1) * b
        for a, b in zip(layers, layers[1:])
    )


def forward(population, X, layers):
    p = len(population)

    a = np.broadcast_to(X, (p, *X.shape))
    k = 0

    for i, (n, m) in enumerate(
        zip(layers, layers[1:])
    ):
        W = population[:, k:k + n * m].reshape(p, n, m)
        k += n * m

        b = population[:, k:k + m][:, None, :]
        k += m

        a = a @ W + b

        if i < len(layers) - 2:
            a = np.tanh(a)

    return a[..., 0]


def mse(population, X, z, layers):
    return np.mean(
        (forward(population, X, layers) - z[None, :]) ** 2,
        axis=1
    )