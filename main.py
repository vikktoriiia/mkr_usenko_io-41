import tkinter as tk
from tkinter import ttk, messagebox

import threading
import queue
import time

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg
)

from neural_network import (
    LAYERS,
    forward,
    chromosome_size
)

from genetic_algorithm import train
from structural_synthesis import search
from utils import function, datasets


# Колірна палітра інтерфейсу
BG = '#FFF5F8'
PANEL = '#FCE4EC'
ACCENT = '#D98EAC'
DARK = '#593747'


class App:

    def __init__(self, root):

        self.root = root

        root.title('Модульна контрольна робота')
        root.geometry('1100x760')
        root.configure(bg=BG)

        # Налаштування стилів
        style = ttk.Style()
        style.theme_use('clam')

        style.configure(
            '.',
            background=BG,
            foreground=DARK,
            font=('Arial', 11)
        )

        style.configure(
            'TNotebook.Tab',
            padding=(20, 10)
        )

        style.map(
            'TNotebook.Tab',
            background=[('selected', PANEL)]
        )

        style.configure(
            'Accent.TButton',
            background=ACCENT,
            foreground=DARK,
            padding=10
        )

        style.map(
            'Accent.TButton',
            background=[
                ('active', '#F4C2D7')
            ]
        )

        # Інформація про виконавця роботи
        tk.Label(
            root,
            text='варіант №61',
            font=('Arial', 11),
            bg=BG,
            fg=DARK
        ).pack(pady=(10, 2))

        tk.Label(
            root,
            text='виконала студентка групи ІО-41 Усенко Вікторія',
            font=('Arial', 10),
            bg=BG,
            fg=DARK
        ).pack(pady=(0, 8))

        # Створення вкладок
        self.tabs = ttk.Notebook(root)

        self.tabs.pack(
            fill='both',
            expand=True,
            padx=18,
            pady=8
        )

        self.fields = []
        self.buttons = []
        self.results = []
        self.canvases = []
        self.figures = []

        self.q = queue.Queue()
        self.cancel = threading.Event()

        self.busy = False
        self.logwin = None

        # Параметричний та структурний синтез
        for structural in (False, True):
            self.build(structural)

        root.after(100, self.poll)

    # Створення графічних вкладок
    def build(self, s):

        page = ttk.Frame(self.tabs)

        self.tabs.add(
            page,
            text=(
                'Структурний синтез'
                if s
                else 'Параметричний синтез'
            )
        )

        top = ttk.Frame(page)

        top.pack(
            fill='x',
            padx=12,
            pady=10
        )

        fields = {}

        # Значення параметрів за замовчуванням
        defaults = {
            'Функція': '(x-y)*sin(x+y)',
            'Початок': '0',
            'Кінець': '5',
            'Цільова MSE': '0.03',
            'Популяція': '60' if s else '120',
            'Покоління': '350' if s else '2000'
        }

        # Додаткові параметри структурного синтезу
        if s:
            defaults.update({
                'Макс. нейронів': '29',
                'Популяція структур': '10',
                'Покоління структур': '12'
            })

        # Створення полів введення
        for i, (name, value) in enumerate(
            defaults.items()
        ):

            r, c = divmod(i, 3)

            ttk.Label(
                top,
                text=name
            ).grid(
                row=r,
                column=2 * c,
                sticky='w',
                padx=5,
                pady=4
            )

            v = tk.StringVar(value=value)

            e = ttk.Entry(
                top,
                textvariable=v,
                width=23 if i == 0 else 11
            )

            e.grid(
                row=r,
                column=2 * c + 1,
                sticky='ew',
                padx=5
            )

            fields[name] = v

            # Функція основного завдання фіксована
            if not s and i == 0:
                e.state(['readonly'])

        self.fields.append(fields)

        # Панель кнопок
        bar = ttk.Frame(page)

        bar.pack(
            fill='x',
            padx=12
        )

        button = ttk.Button(
            bar,
            text=(
                'Почати пошук'
                if s
                else 'Навчити мережу'
            ),
            style='Accent.TButton',
            command=lambda: self.start(int(s))
        )

        button.pack(side='left')

        self.buttons.append(button)

        ttk.Button(
            bar,
            text='Зупинити',
            command=self.cancel.set
        ).pack(
            side='left',
            padx=8
        )

        ttk.Button(
            bar,
            text='Журнал ГА',
            command=self.show_log
        ).pack(side='left')

        # Область результатів
        result = tk.StringVar(
            value='Очікування запуску'
        )

        self.results.append(result)

        ttk.Label(
            page,
            textvariable=result,
            wraplength=1000
        ).pack(
            fill='x',
            padx=14,
            pady=10
        )

        # Область побудови графіків
        fig = Figure(
            figsize=(10, 4),
            facecolor=BG
        )

        canvas = FigureCanvasTkAgg(
            fig,
            master=page
        )

        canvas.get_tk_widget().pack(
            fill='both',
            expand=True,
            padx=8,
            pady=8
        )

        self.figures.append(fig)
        self.canvases.append(canvas)

    # Окреме вікно журналу роботи ГА
    def show_log(self):

        if (
            self.logwin is not None
            and self.logwin.winfo_exists()
        ):
            self.logwin.deiconify()
            self.logwin.lift()
            return

        self.logwin = tk.Toplevel(self.root)

        self.logwin.title(
            'Журнал генетичного алгоритму'
        )

        self.logwin.geometry('850x470')
        self.logwin.configure(bg=BG)

        self.logwin.protocol(
            'WM_DELETE_WINDOW',
            self.logwin.withdraw
        )

        self.logtext = tk.Text(
            self.logwin,
            bg=BG,
            fg=DARK,
            wrap='word',
            font=('Consolas', 11)
        )

        self.logtext.pack(
            fill='both',
            expand=True,
            padx=10,
            pady=10
        )

    # Запуск навчання або пошуку архітектури
    def start(self, i):

        if self.busy:
            return

        try:

            p = {
                k: v.get()
                for k, v in self.fields[i].items()
            }

            f = function(p['Функція'])

            lo = float(p['Початок'])
            hi = float(p['Кінець'])

            target = float(p['Цільова MSE'])
            size = int(p['Популяція'])
            gens = int(p['Покоління'])

            # Перевірка вхідних параметрів
            if (
                not all(np.isfinite([lo, hi, target]))
                or not lo < hi
                or target <= 0
                or not 4 <= size <= 500
                or not 1 <= gens <= 20000
            ):
                raise ValueError(
                    'Перевірте інтервал, MSE, '
                    'популяцію (4–500), '
                    'покоління (1–20000)'
                )

            if i:

                maxn = int(p['Макс. нейронів'])

                outer = int(
                    p['Популяція структур']
                )

                og = int(
                    p['Покоління структур']
                )

                if (
                    not 4 <= maxn <= 100
                    or not 4 <= outer <= 100
                    or not 1 <= og <= 100
                ):
                    raise ValueError(
                        'Нейрони: 4–100; '
                        'популяція структур: 4–100; '
                        'покоління структур: 1–100'
                    )

            # Формування вибірок
            data = datasets(f, lo, hi)

        except Exception as e:

            messagebox.showerror(
                'Помилка',
                str(e)
            )

            return

        self.busy = True

        self.cancel.clear()

        self.show_log()

        self.logtext.delete('1.0', 'end')

        self.logtext.insert(
            'end',
            str(p) + '\n'
        )

        self.results[i].set(
            'Виконується пошук…'
        )

        for b in self.buttons:
            b.state(['disabled'])

        # Обчислення в окремому потоці
        def worker():

            try:

                t = time.perf_counter()

                (X, z), (V, v), (T, u) = data

                log = lambda s: self.q.put(
                    ('log', s)
                )

                stop = self.cancel.is_set

                # Структурний синтез
                if i:

                    r = search(
                        X,
                        z,
                        V,
                        v,
                        max_neurons=maxn,
                        target=target,
                        size=outer,
                        generations=og,
                        inner_size=size,
                        inner_generations=gens,
                        log=log,
                        stop=stop
                    )

                    if r is None:

                        self.q.put((
                            'error',
                            i,
                            'Пошук зупинено'
                        ))

                        return

                    layers, w, loss, outerhist, ve = r

                # Параметричний синтез
                else:

                    layers = LAYERS

                    w, loss = train(
                        layers,
                        X,
                        z,
                        size=size,
                        generations=gens,
                        target=target,
                        log=log,
                        stop=stop
                    )

                    outerhist = None
                    ve = None

                # Тестування нейронної мережі
                pred = forward(
                    w[None, :],
                    T,
                    layers
                )[0]

                err = float(
                    np.mean((pred - u) ** 2)
                )

                mae = float(
                    np.mean(abs(pred - u))
                )

                # Дані для побудови 3D-графіків
                a, b = np.meshgrid(
                    np.linspace(lo, hi, 50),
                    np.linspace(lo, hi, 50)
                )

                xx = np.column_stack(
                    (a.ravel(), b.ravel())
                )

                zz = f(a, b)

                pp = forward(
                    w[None, :],
                    2 * (xx - lo) / (hi - lo) - 1,
                    layers
                )[0].reshape(a.shape)

                # Передавання результатів до GUI
                self.q.put((
                    'done',
                    i,
                    layers,
                    loss,
                    outerhist,
                    ve,
                    err,
                    mae,
                    time.perf_counter() - t,
                    a,
                    b,
                    zz,
                    pp,
                    target,
                    stop()
                ))

            except Exception as e:

                self.q.put((
                    'error',
                    i,
                    str(e)
                ))

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    # Оновлення графічного інтерфейсу
    def poll(self):

        try:

            while True:

                msg = self.q.get_nowait()

                kind = msg[0]

                # Виведення журналу
                if kind == 'log':

                    self.logtext.insert(
                        'end',
                        msg[1] + '\n'
                    )

                    self.logtext.see('end')

                    continue

                self.busy = False

                for b in self.buttons:
                    b.state(['!disabled'])

                # Обробка помилок
                if kind == 'error':

                    self.results[msg[1]].set(
                        msg[2]
                    )

                    continue

                (
                    _,
                    i,
                    layers,
                    loss,
                    oh,
                    ve,
                    err,
                    mae,
                    elapsed,
                    a,
                    b,
                    z,
                    p,
                    target,
                    cancelled
                ) = msg

                selected = ve if i else loss[-1]

                # Причина завершення алгоритму
                status = (
                    'Зупинено'
                    if cancelled
                    else 'Ціль досягнуто'
                    if selected <= target
                    else 'Ліміт поколінь; ціль не досягнуто'
                )

                # Виведення результатів
                self.results[i].set(
                    f'{status} | '
                    f'Архітектура: '
                    f'{"–".join(map(str, layers))} | '
                    f'Нейронів: {sum(layers)} | '
                    f'Генів: {chromosome_size(layers)}\n'
                    f'MSE навчання: {loss[-1]:.6f} | '
                    + (
                        f'MSE валідації: {ve:.6f} | '
                        if i else ''
                    )
                    + f'MSE тесту: {err:.6f} | '
                    f'RMSE: {np.sqrt(err):.6f} | '
                    f'MAE: {mae:.6f} | '
                    f'{elapsed:.2f} с'
                )

                # Очищення попередніх графіків
                fig = self.figures[i]

                fig.clear()

                limits = (
                    min(z.min(), p.min()),
                    max(z.max(), p.max())
                )

                # Побудова тривимірних графіків
                for j, (values, title) in enumerate((
                    (z, 'Задана функція'),
                    (p, 'Апроксимація')
                )):

                    ax = fig.add_subplot(
                        1,
                        3,
                        j + 1,
                        projection='3d'
                    )

                    ax.plot_surface(
                        a,
                        b,
                        values,
                        cmap='RdPu'
                    )

                    ax.set(
                        title=title,
                        xlabel='x',
                        ylabel='y',
                        zlabel='z',
                        zlim=limits
                    )

                # Графік зміни похибки
                ax = fig.add_subplot(133)

                h = oh if i else loss

                ax.plot(
                    np.arange(1, len(h) + 1),
                    h,
                    color='#B85C85',
                    marker='o' if len(h) <= 20 else None,
                    markersize=5,
                    linewidth=2
                )

                if len(h) == 1:
                    ax.set_xlim(0.5, 1.5)
                    ax.set_xticks([1])

                if i:
                    ax.axhline(
                        y=target,
                        color='#D98EAC',
                        linestyle='--',
                        label='Цільова MSE'
                    )
                    ax.legend()

                ax.set(
                    title='Динаміка MSE',
                    xlabel='Покоління',
                    ylabel='MSE'
                )

                ax.grid(alpha=0.25)

                fig.tight_layout()

                self.canvases[i].draw()

        except queue.Empty:
            pass

        finally:
            self.root.after(100, self.poll)


# Точка входу в програму
if __name__ == '__main__':

    root = tk.Tk()

    App(root)

    root.mainloop()