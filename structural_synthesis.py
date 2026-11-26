import numpy as np

from genetic_algorithm import train
from neural_network import mse, chromosome_size


def search(
    X,
    z,
    V,
    v,
    *,
    max_neurons=29,
    target=0.01,
    size=10,
    generations=12,
    inner_size=60,
    inner_generations=350,
    log=lambda s: None,
    stop=lambda: False
):
    rng = np.random.default_rng(77)

    # Два входи та один вихід фіксовані
    budget = max_neurons - 3

    # Коригування некоректної архітектури
    def repair(h):
        h = list(h[:5]) or [1]
        h = [max(1, int(n)) for n in h]

        while sum(h) > budget:
            i = int(np.argmax(h))

            if h[i] > 1:
                h[i] -= 1
            else:
                h.pop()

        return tuple(h)

    # Генерування випадкової архітектури
    def random_h():
        return repair(
            rng.integers(
                1,
                min(10, budget) + 1,
                size=rng.integers(
                    1, min(5, budget) + 1
                )
            )
        )

    # Початкова популяція архітектур
    pop = [random_h() for _ in range(size)]

    cache = {}
    history = []
    best = None

    # Критерій оцінювання архітектури
    def key(r):
        err, k = r[0], r[1]

        if err <= target:
            return (0, k, err)

        return (1, err, k)

    for g in range(generations):

        rows = []

        for h in pop:

            if stop():
                break

            if h not in cache:

                # Декодування хромосоми
                layers = (2, *h, 1)

                # Навчання ваг нейронної мережі
                w, loss = train(
                    layers,
                    X,
                    z,
                    size=inner_size,
                    generations=inner_generations,
                    target=target,
                    seed=42,
                    stop=stop
                )

                # Оцінювання на валідаційній вибірці
                err = float(
                    mse(
                        w[None, :], V, v, layers
                    )[0]
                )

                k = chromosome_size(layers)

                cache[h] = (
                    err, k, h, w, loss
                )

            r = cache[h]
            rows.append(r)

            # Виведення проміжних результатів
            log(
                f'Структурне покоління {g + 1}: '
                f'{(2, *h, 1)} | '
                f'MSE валідації = {r[0]:.6f} | '
                f'параметрів {r[1]}'
            )

            if best is None or key(r) < key(best):
                best = r

        if best is None:
            return None

        history.append(best[0])

        # Критерії завершення пошуку
        if (
            stop()
            or not rows
            or best[0] <= target
            or g == generations - 1
        ):
            break

        # Селекція архітектур
        rows.sort(key=key)

        pool = rows[
            :max(2, len(rows) // 2)
        ]

        # Збереження елітних архітектур
        pop = [r[2] for r in rows[:2]]

        while len(pop) < size:

            a = pool[
                rng.integers(len(pool))
            ][2]

            b = pool[
                rng.integers(len(pool))
            ][2]

            # Схрещування архітектур
            h = list(
                a[:rng.integers(len(a) + 1)]
                + b[rng.integers(len(b) + 1):]
            ) or [1]

            # Структурна мутація
            if rng.random() < 0.8:

                op = rng.integers(3)

                # Зміна кількості нейронів
                if op == 0:
                    h[rng.integers(len(h))] += int(
                        rng.choice([-2, -1, 1, 2])
                    )

                # Додавання прихованого шару
                elif op == 1:
                    h.insert(
                        rng.integers(len(h) + 1),
                        int(rng.integers(1, 5))
                    )

                # Видалення прихованого шару
                elif len(h) > 1:
                    h.pop(
                        rng.integers(len(h))
                    )

            pop.append(repair(h))

    err, k, h, w, loss = best

    return (
        (2, *h, 1),
        w,
        loss,
        np.array(history),
        err
    )