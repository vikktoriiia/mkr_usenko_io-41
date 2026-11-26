import ast
import numpy as np


# Дозволені математичні функції
FUNCS = {
    n: getattr(np, n)
    for n in (
        'sin',
        'cos',
        'tan',
        'exp',
        'log',
        'sqrt',
        'abs',
        'tanh'
    )
}
def function(expression):
    try:
        tree = ast.parse(
            expression.replace('^', '**'),
            mode='eval'
        )
    except SyntaxError:
        raise ValueError(
            'Некоректний запис математичної функції. '
            'Перевірте формулу та повторіть спробу.'
        ) from None

    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.UAdd,
        ast.USub
    )

    # Перевірка введеної математичної функції
    for n in ast.walk(tree):

        if not isinstance(n, allowed):
            raise ValueError(
                'Недопустимий елемент формули'
            )

        if isinstance(n, ast.Name):
            if n.id not in {
                'x', 'y', 'pi', 'e', *FUNCS
            }:
                raise ValueError(
                    'Невідоме ім’я: ' + n.id
                )

        if isinstance(n, ast.Call):
            if (
                not isinstance(n.func, ast.Name)
                or n.func.id not in FUNCS
                or len(n.args) != 1
                or n.keywords
            ):
                raise ValueError(
                    'Недопустима функція'
                )

        if isinstance(n, ast.Constant):
            if type(n.value) not in (int, float):
                raise ValueError(
                    'Очікується число'
                )

    code = compile(
        tree, '<formula>', 'eval'
    )

    def f(x, y):

        with np.errstate(all='ignore'):

            z = np.asarray(
                eval(
                    code,
                    {'__builtins__': {}},
                    {
                        **FUNCS,
                        'x': x,
                        'y': y,
                        'pi': np.pi,
                        'e': np.e
                    }
                ),
                dtype=float
            )

        z = np.broadcast_to(
            z,
            np.broadcast(x, y).shape
        )

        if not np.all(np.isfinite(z)):
            raise ValueError(
                'Функція має невизначені '
                'значення на інтервалі'
            )

        return z

    return f


def datasets(f, lo, hi):

    rng = np.random.default_rng(123)

    # Формування навчальної вибірки
    a, b = np.meshgrid(
        np.linspace(lo, hi, 15),
        np.linspace(lo, hi, 15)
    )

    train = np.column_stack(
        (a.ravel(), b.ravel())
    )

    # Формування валідаційної вибірки
    val = rng.uniform(
        lo, hi, (225, 2)
    )

    # Формування тестової вибірки
    test = rng.uniform(
        lo, hi, (1000, 2)
    )

    # Нормалізація вхідних даних до [-1; 1]
    norm = lambda X: (
        2 * (X - lo) / (hi - lo) - 1
    )

    return [
        (norm(X), f(*X.T))
        for X in (train, val, test)
    ]