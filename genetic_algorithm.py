import numpy as np

from neural_network import chromosome_size, mse


def train(
    layers,
    X,
    z,
    *,
    size=120,
    generations=2000,
    target=0.01,
    mutation=0.12,
    seed=42,
    log=lambda s: None,
    stop=lambda: False
):
    rng = np.random.default_rng(seed)

    # Визначення довжини хромосоми
    k = chromosome_size(layers)

    # Кількість елітних особин
    elite = max(1, size // 20)

    # Випадкова ініціалізація початкової популяції
    pop = rng.uniform(-1, 1, (size, k))

    history = []

    best = None
    best_error = float('inf')

    for g in range(generations):

        # Оцінювання хромосом популяції
        errors = mse(pop, X, z, layers)

        # Сортування особин за значенням похибки
        order = np.argsort(errors)

        current_error = float(errors[order[0]])

        # Збереження найкращої хромосоми
        if current_error < best_error:

            best_error = current_error
            best = pop[order[0]].copy()

        history.append(best_error)

        # Виведення інформації про навчання
        if (
            g % 100 == 0
            or g == generations - 1
            or best_error <= target
            or stop()
        ):
            log(
                f'Покоління {g + 1}: '
                f'MSE = {best_error:.6f}'
            )

        # Перевірка критеріїв завершення
        if (
            best_error <= target
            or g == generations - 1
            or stop()
        ):
            break

        count = size - elite

        # Турнірна селекція
        candidates = rng.integers(
            0,
            size,
            (2, count, 3)
        )

        winners = np.take_along_axis(
            candidates,
            np.argmin(
                errors[candidates],
                axis=2
            )[..., None],
            axis=2
        )[..., 0]

        parent1, parent2 = pop[winners]

        # Арифметичне схрещування
        alpha = rng.random((count, 1))

        children = (
            alpha * parent1
            + (1 - alpha) * parent2
        )

        # Поступове зменшення сили мутації
        progress = g / max(1, generations - 1)

        sigma = (
            0.15 * (1 - progress) + 0.005
        )

        # Гаусівська мутація
        mutation_mask = (
            rng.random(children.shape) < mutation
        )

        mutation_values = rng.normal(
            0,
            sigma,
            children.shape
        )

        children += (
            mutation_mask * mutation_values
        )

        # Формування нового покоління
        # зі збереженням елітних хромосом
        pop = np.vstack(
            (
                pop[order[:elite]],
                children
            )
        )

    return best, np.array(history)