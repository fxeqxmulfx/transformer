---
title: 'Трансформер с weight decay решает $(a/b + c) \bmod 97$ на парах, которых не видел'
---

$$\forall a, c \in \{0, \dots, 96\}\ \ \forall b \in \{1, \dots, 96\}\ \ \exists!\, q \in \{0, \dots, 96\}:\ \left(\frac{a}{b} + c\right) \bmod 97 = q$$

```python
def check_division_plus_97():
    for a in range(97):
        for b in range(1, 97):
            for c in range(97):
                solutions = 0
                for q in range(97):
                    # (a / b + c) mod 97 = q  ⇔  q − c ≡ a / b  ⇔  b · (q − c) ≡ a  (mod 97)
                    if (b * (q - c)) % 97 == a:
                        solutions += 1
                if solutions != 1:
                    return f"For a = {a}, b = {b} and c = {c}, found {solutions} solutions."

    return "Each of the 903,264 operand triples has exactly one solution."


print(check_division_plus_97())
```

```
Each of the 903,264 operand triples has exactly one solution.
```

**Выборка.** Все четвёрки — операнды и ответ:

$$\begin{gathered} D = \Bigl\{(a, b, c, q):\ a, c \in \{0, \dots, 96\},\ b \in \{1, \dots, 96\},\ q = \Bigl(\frac{a}{b} + c\Bigr) \bmod 97\Bigr\}, \\[4pt] |D| = 97 \cdot 96 \cdot 97 = 903\,264. \end{gathered}$$

Четвёрки одной пары — частного $x$ и сдвига $c$:

$$D_{x,c} = \Bigl\{(a, b, c, q) \in D : \frac{a}{b} \bmod 97 = x\Bigr\},\qquad (x, c) \in \mathbb{Z}_{97}^2,\qquad |\mathbb{Z}_{97}^2| = 9\,409.$$

Условие $\frac{a}{b} \bmod 97 = x$ — это сравнение $\frac{a}{b} \equiv x \pmod{97}$. Умножив его на $b$, получим $a$; прибавив $c$ — ответ:

$$\begin{gathered} \frac{a}{b} \equiv x \pmod{97} \iff a\,b^{-1}\,b \equiv x\,b \pmod{97} \iff a = x\,b \bmod 97, \\[4pt] q = \Bigl(\frac{a}{b} + c\Bigr) \bmod 97 \implies q \equiv \frac{a}{b} + c \equiv x + c \pmod{97} \implies q = (x + c) \bmod 97. \end{gathered}$$

Деление на $b$ — умножение на $b^{-1}$, которое существует, потому что $b \neq 0$ и 97 простое. Поскольку $b^{-1}\,b \equiv 1$, множитель $b$ сокращается. Обратно — умножение на $b^{-1}$.

В четвёрке $(a, b, c, q) \in D_{x,c}$ сдвиг $c$ задан индексом, а $a$ и $q$ по этим двум строкам выражаются через $b$. Обратно, при любом $b \in \{1, \dots, 96\}$ четвёрка $(x b \bmod 97,\ b,\ c,\ (x + c) \bmod 97)$ лежит в $D_{x,c}$: обратный переход первой строки даёт $\frac{a}{b} \equiv x$, вторая строка — её $q$. Разные $b$ дают разные четвёрки, поэтому

$$D_{x,c} = \bigl\{(x b \bmod 97,\ b,\ c,\ (x + c) \bmod 97) : b \in \{1, \dots, 96\}\bigr\},\qquad |D_{x,c}| = 96.$$

Четвёрка $(a, b, c, q) \in D$ лежит в $D_{x',c'}$ тогда и только тогда, когда $x' = \frac{a}{b} \bmod 97$ и $c' = c$, то есть ровно в одном из этих множеств. Поэтому

$$D = \bigsqcup_{(x, c) \in \mathbb{Z}_{97}^2} D_{x,c},\qquad |D| = 9\,409 \cdot 96 = 903\,264.$$

**Разбиение.** Выберем случайно, без возвращения, 500 пар $(x_1, c_1), \dots, (x_{500}, c_{500}) \in \mathbb{Z}_{97}^2$: каждая следующая — равновероятно из ещё не выбранных. Скрытые пары:

$$H = \{(x_1, c_1), \dots, (x_{500}, c_{500})\},\qquad |H| = 500.$$

Все четвёрки пар из $H$ прячем:

$$D_{\mathrm{hidden}} = \Bigl\{(a, b, c, q) \in D : \Bigl(\frac{a}{b} \bmod 97,\ c\Bigr) \in H\Bigr\} = \bigsqcup_{(x, c) \in H} D_{x,c}.$$

Из остальных $855\,264$ четвёрок $D \setminus D_{\mathrm{hidden}}$ так же выберем случайно, без возвращения, половину $|D|$: $\omega_1, \dots, \omega_{451\,632}$. Обучение — они, отложенные — остаток:

$$D_{\mathrm{train}} = \{\omega_1, \dots, \omega_{451\,632}\},\qquad D_{\mathrm{held}} = D \setminus (D_{\mathrm{train}} \sqcup D_{\mathrm{hidden}}).$$

Итого

$$D = D_{\mathrm{train}} \sqcup D_{\mathrm{held}} \sqcup D_{\mathrm{hidden}},\qquad 903\,264 = 451\,632 + 403\,632 + 48\,000.$$

Тест — $D_{\mathrm{held}} \sqcup D_{\mathrm{hidden}}$, по размеру как обучение.

Пакет обучения — 2048 четвёрок из $D_{\mathrm{train}}$, равномерно с возвращением. Точность считается отдельно на $D_{\mathrm{train}}$, $D_{\mathrm{held}}$ и $D_{\mathrm{hidden}}$.

**Эмбеддинги.** Трансформер работает с векторами, а не с числами. Число в вектор переводит функция $e$. Её задаёт таблица $E$ со строками $E_0, \dots, E_{96}$: $e(n)$ — строка $n$, нормированная так, что средний квадрат её координат почти 1.

$$\begin{gathered} E = \begin{pmatrix} E_0 \\ E_1 \\ \vdots \\ E_{96} \end{pmatrix} \in \mathbb{R}^{97 \times 128},\qquad 97 \cdot 128 = 12\,416\ \text{параметров}, \\[4pt] e : \{0, \dots, 96\} \to \mathbb{R}^{128},\qquad e(n) = \frac{E_n}{\sqrt{\frac{1}{128}\lVert E_n \rVert^2 + 10^{-5}}}. \end{gathered}$$

Вектор $e(n)$ — *эмбеддинг* (embedding) числа $n$. Функция одна на все числа: $a$, $b$, $c$ и кандидаты в ответ $q$ переводит одна и та же $e$. Перед подачей в трансформер к каждому операнду применяется $e$:

$$(a, b, c) \mapsto \bigl(e(a), e(b), e(c)\bigr),$$

например $(68, 52, 1) \mapsto \bigl(e(68), e(52), e(1)\bigr)$. В начале все $97 \cdot 128$ координат $E$ независимы и гауссовы, со средним 0 и стандартным отклонением $1/\sqrt{128}$:

$$\text{каждая координата } E \sim \mathcal{N}\Bigl(0, \frac{1}{128}\Bigr).$$

Дальше $E$ меняет обучение.

**Веса.** Трансформер — функция $f_W$, где $W$ — набор всех его весов. Она принимает три эмбеддинга и выдаёт три вектора, по одному на позицию:

$$f_W : (\mathbb{R}^{128})^3 \to (\mathbb{R}^{128})^3,\qquad \bigl(e(a), e(b), e(c)\bigr) \mapsto (h_a, h_b, h_c).$$

Позиция видит только себя и предыдущие: $h_a$ зависит от $e(a)$, $h_b$ — от $e(a), e(b)$, и только $h_c$ — от всех трёх операндов.

**Ответ и потеря.** Последний выход $h_c$ умножается на матрицу, столбцы которой — эмбеддинги всех чисел, и каждый кандидат в ответ получает оценку:

$$z = h_c\, \bigl(e(0)\ \ e(1)\ \cdots\ e(96)\bigr) \in \mathbb{R}^{97},\qquad z_n = \langle h_c, e(n) \rangle,\quad n \in \{0, \dots, 96\}.$$

Softmax переводит оценки в вероятности:

$$p_n = \frac{\exp z_n}{\sum_{n'=0}^{96} \exp z_{n'}}.$$

Потеря на четвёрке — минус логарифм вероятности правильного ответа:

$$\ell(a, b, c, q) = -\log p_q.$$

Обучение уменьшает её среднее по пакету. Ответ модели — кандидат с наибольшей оценкой, $\arg\max_n z_n$.

**Код** (`two_bases.py`):

```{.python include="two_bases.py"}
```

**Что делает `read`.** Все имена ниже — из кода `read`, `spectrum`, `fold` и `through`, индексы в квадратных скобках — как в коде. Буквы $a, b, c, q, x$, множества $D$, $D_{x,c}$, эмбеддинги $e(\cdot)$ и выходы $h_a, h_b, h_c$ — из начала статьи.

1. **Когда.** `train` вызывает `read(model)`, когда `update_number` делится на `read_every` = 5000, и на последнем обновлении, 441 047-м: 88 раз на обновлениях 5000, 10 000, …, 440 000 и ещё один раз, всего 89. На входе только `model` с текущими весами. Из-за `@torch.no_grad()` градиенты не считаются, веса не меняются.

2. **Задачи.** Задача `task` — четвёрка $(a, b, c, q)$ из $D$, строка таблицы `table`. `rows` — все задачи, скрытые тоже, целыми числами `int64`. Строки упорядочены по $a$, при равных $a$ — по $b$ от 1, при равных $a$ и $b$ — по $c$ от 0 до 96. Первые строки `read` задают
$$\mathtt{tasks} = 903\,264,\qquad \mathtt{outputs} = 2 \cdot 4 + 1 = 9,\qquad \mathtt{width} = 128:$$
`tasks` — число строк `rows`; `outputs` — дважды число блоков плюс один (у `model.gain` по строке на блок); `width` — длина строки `model.table`. Задачи идут кусками `chunk` по 65 536 строк: $903\,264 = 13 \cdot 65\,536 + 51\,296$, то есть 13 полных кусков и последний из 51 296 строк.

3. **states.** `model(chunk[:, :3], keep=True)` получает $a, b, c$ без $q$. С `keep=True` модель отдаёт векторы всех своих выходов, а не только последнего: `states[output, task, position]` — вектор из `width` = 128 чисел FP32, где
    - `output` от 0 до 8 — выход в порядке `OUTPUT_NAMES`: 0 — `table`, сами эмбеддинги $e(a), e(b), e(c)$; затем `attention1`, `feed_forward1`, …, `attention4`, `feed_forward4`, после каждого подслоя. Выход 8 — это $h_a, h_b, h_c$;
    - `task` — номер задачи в куске;
    - `position` — позиция: 0 у $a$, 1 у $b$, 2 у $c$.

    Массив куска — $9 \cdot 65\,536 \cdot 3 \cdot 128 \approx 2{,}3 \cdot 10^8$ чисел, 906 МБ; для всех задач сразу он занял бы 12,5 ГБ, поэтому задачи идут кусками.

4. **quotient.** `quotient = (chunk[:, 3] - chunk[:, 2]) % MODULUS`, то есть у каждой задачи куска $\mathtt{quotient} = (q - c) \bmod 97$. Это $a/b \bmod 97$, то есть $x$ из начала статьи:
$$\begin{gathered} q = \Bigl(\frac{a}{b} + c\Bigr) \bmod 97 \implies q \equiv \frac{a}{b} + c \pmod{97} \implies \\ q - c \equiv \frac{a}{b} \pmod{97} \implies (q - c) \bmod 97 = \frac{a}{b} \bmod 97. \end{gathered}$$
Последний шаг: оба числа лежат среди $0, \dots, 96$ и сравнимы по модулю 97, а два разных числа из $0, \dots, 96$ несравнимы. Позицию $a$ `read` не берёт: `states[output, task, 0]` зависит только от $a$, а по одному $a$ `quotient` не узнать (кроме $a = 0$: тогда `quotient` = 0).

5. **sums.** Цикл по `group` проходит три группы, по одной на ключ результата:
    - `group` = 0, `quotient_at_b`: `position` = 1, `subgroup_of_task` = `quotient`;
    - `group` = 1, `quotient_at_c`: `position` = 2, `subgroup_of_task` = `quotient`;
    - `group` = 2, `answer_at_c`: `position` = 2, `subgroup_of_task` = `chunk[:, 3]`, то есть $q$.

    `index_add_` прибавляет вектор каждой задачи на позиции `position` к сумме подгруппы с номером её `subgroup_of_task`, во всех выходах сразу: внутри куска во FP32, между кусками во FP64 (`.double()`). После всех кусков, когда `task` пробегает все 903 264 задачи, для каждой подгруппы `subgroup` от 0 до 96
$$\mathtt{sums}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] = \sum_{\mathtt{task}:\ \mathtt{subgroup\_of\_task} = \mathtt{subgroup}} \mathtt{states}[\mathtt{output}, \mathtt{task}, \mathtt{position}].$$
В каждой подгруппе 9312 задач. В `quotient_at_b` и `quotient_at_c` подгруппа `subgroup` — задачи с `quotient` = `subgroup`, то есть $D_{\mathtt{subgroup},\,c}$ при всех 97 значениях $c$, по 96 задач в каждом: $97 \cdot 96 = 9312$. В `answer_at_c` — задачи с $q$ = `subgroup`; так как $q = (x + c) \bmod 97$, это задачи с $\mathtt{quotient} = (\mathtt{subgroup} - c) \bmod 97$ (п. 4), то есть $D_{(\mathtt{subgroup} - c) \bmod 97,\ c}$ при каждом из 97 значений $c$: снова 9312.

    Например, у задачи $(68, 52, 1, 62)$ `quotient` = 61. Её вектор на $b$ идёт в подгруппу 61 группы `quotient_at_b`, а вектор на $c$ — в подгруппу 61 группы `quotient_at_c` и в подгруппу 62 группы `answer_at_c`.

6. **vector_sum и square_sum.** `states[:, :, 1:]` — позиции 1 и 2, то есть $b$ и $c$; в `vector_sum` и `square_sum` у них номера на единицу меньше, 0 и 1. Сумма векторов и сумма квадратов их длин по всем задачам, при `position` = 1 и 2:
$$\mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}] = \sum_{\mathtt{task}} \mathtt{states}[\mathtt{output}, \mathtt{task}, \mathtt{position}],$$
$$\mathtt{square\_sum}[\mathtt{position} - 1, \mathtt{output}] = \sum_{\mathtt{task}} \lVert \mathtt{states}[\mathtt{output}, \mathtt{task}, \mathtt{position}] \rVert^2.$$
Подгруппы одной группы делят все задачи без пересечений, поэтому
$$\sum_{\mathtt{subgroup}=0}^{96} \mathtt{sums}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] = \mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}].$$

7. **scores.** `states[-1, :, -1]` — выход 8 на позиции $c$, то есть $h_c$ каждой задачи куска; `root_mean_square_normalize(model.table, 1e-5)` — эмбеддинги $e(0), \dots, e(96)$. Их произведение — оценки всех кандидатов, как при обучении:
$$\mathtt{scores}[\mathtt{task}, \mathtt{candidate}] = \langle \mathtt{states}[8, \mathtt{task}, 2],\ e(\mathtt{candidate}) \rangle,\qquad \mathtt{candidate} \in \{0, \dots, 96\}.$$
После всех кусков `torch.cat(scores)` — матрица $903\,264 \times 97$, строки в порядке `rows`.

8. **means.** `tasks / MODULUS` = 903 264 / 97 = 9312 — размер подгруппы (п. 5), поэтому
$$\mathtt{means}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] = \frac{\mathtt{sums}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}]}{9312}$$
— средний вектор подгруппы. `position_of_group` = [0, 1, 1] — номер позиции группы в `vector_sum` и `square_sum`, то есть `position` − 1: $b$ у `quotient_at_b`, $c$ у `quotient_at_c` и `answer_at_c`.

9. **centered.** `vector_sum / tasks` — средний вектор всех задач; `[position_of_group]` берёт его на позиции группы, `None` повторяет его для всех 97 подгрупп:
$$\begin{aligned} \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] = {}&\mathtt{means}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] \\ &- \frac{\mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}]}{\mathtt{tasks}}. \end{aligned}$$
Сумма по подгруппам равна 0: по п. 6 и 8 сумма `means` по подгруппам равна `vector_sum / 9312`, среднее вычитается 97 раз, а $\mathtt{tasks} = 97 \cdot 9312$:
$$\begin{aligned} \sum_{\mathtt{subgroup}=0}^{96} \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] &= \frac{\mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}]}{9312} \\ &\quad - \frac{97 \cdot \mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}]}{97 \cdot 9312} = 0. \end{aligned}$$

10. **explained.** Доля разброса между подгруппами во всём разбросе:
$$\mathtt{explained}[\mathtt{group}][\mathtt{output}] = \frac{\text{разброс между подгруппами}}{\text{весь разброс}},$$
$$\text{разброс между подгруппами} = 9312 \sum_{\mathtt{subgroup}=0}^{96} \lVert \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] \rVert^2,$$
$$\text{весь разброс} = \mathtt{square\_sum}[\mathtt{position} - 1, \mathtt{output}] - \frac{\lVert \mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}] \rVert^2}{\mathtt{tasks}}.$$
Весь разброс — сумма квадратов отклонений векторов задач от их общего среднего `vector_sum / tasks`. Раскроем квадрат отклонения и сложим по задачам. Сумма $\lVert \mathtt{states}[\mathtt{output}, \mathtt{task}, \mathtt{position}] \rVert^2$ — это `square_sum`. Удвоенное скалярное произведение суммы векторов, `vector_sum`, на среднее даёт $2 \lVert \mathtt{vector\_sum} \rVert^2 / \mathtt{tasks}$. Квадрат длины среднего, взятый `tasks` раз, даёт $\lVert \mathtt{vector\_sum} \rVert^2 / \mathtt{tasks}$. Итого $\mathtt{square\_sum} - 2 \lVert \mathtt{vector\_sum} \rVert^2 / \mathtt{tasks} + \lVert \mathtt{vector\_sum} \rVert^2 / \mathtt{tasks}$ — формула выше; индексы везде $[\mathtt{position} - 1, \mathtt{output}]$.

    Отклонение вектора задачи от общего среднего складывается из `centered` её подгруппы и отклонения вектора от среднего подгруппы:
$$\begin{aligned} &\mathtt{states}[\mathtt{output}, \mathtt{task}, \mathtt{position}] - \frac{\mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}]}{\mathtt{tasks}} \\ &\quad = \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] \\ &\qquad + \bigl(\mathtt{states}[\mathtt{output}, \mathtt{task}, \mathtt{position}] - \mathtt{means}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}]\bigr), \end{aligned}$$
где `subgroup` — подгруппа задачи. Возведём в квадрат и сложим по 9312 задачам подгруппы. Квадрат `centered` даёт $9312 \lVert \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] \rVert^2$. Перекрёстный член равен 0: сумма скобок по задачам подгруппы — это $\mathtt{sums}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] - 9312 \cdot \mathtt{means}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] = 0$ (п. 8). Остаётся сумма квадратов скобок — разброс внутри подгруппы. Сложив по подгруппам, получаем: весь разброс = разброс между подгруппами + разброс внутри подгрупп. Это разложение — основа дисперсионного анализа (ANOVA), а доля называется $\eta^2$, квадрат корреляционного отношения; обычно её считают для чисел, здесь квадраты сложены по 128 координатам.

    Обе части неотрицательны, поэтому `explained` лежит между 0 и 1. Она равна 0, когда все `centered` нулевые: среднее вектора от подгруппы не зависит. Она равна 1, когда разброса внутри подгрупп нет: вектор целиком определяется подгруппой.

    Пример нуля: в выходе 0 у `quotient_at_b` вектор задачи — это $e(b)$. В подгруппе каждое $b$ встречается 97 раз, по разу в каждом $D_{\mathtt{subgroup},\,c}$, поэтому $\mathtt{sums}[0][0, \mathtt{subgroup}] = 97 \sum_{b=1}^{96} e(b)$ во всех подгруппах, `means` одинаковы, `centered` = 0 и `explained` = 0. В истории там от $10^{-12}$ до $3{,}2 \cdot 10^{-11}$ — ошибки округления.

11. **result.** Для каждой группы `group` с ключом `key` `read` кладёт в `result[key]`:
    - `explained` — `explained[group]`, 9 чисел, по одному на выход;
    - `waves` — `spectrum(means[group], MODULUS)`, по 48 долей на выход (п. 12, 14);
    - `characters` — `spectrum(means[group][:, POWERS_OF_5], NONZERO)`, тоже по 48 (п. 13, 14).

12. **spectrum: волны.** Здесь `values` = `means[group]`, `period` = `MODULUS` = 97. `values.mean(-2, keepdim=True)` — среднее по 97 подгруппам; по п. 6 и 8 оно равно
$$\begin{aligned} \frac{1}{97} \sum_{\mathtt{subgroup}=0}^{96} \mathtt{means}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] &= \frac{\mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}]}{97 \cdot 9312} \\ &= \frac{\mathtt{vector\_sum}[\mathtt{position} - 1, \mathtt{output}]}{\mathtt{tasks}}, \end{aligned}$$
так что `values` минус среднее — это `centered[group]` (п. 9). `torch.fft.fft(..., dim=-2)` — дискретное преобразование Фурье по подгруппам, `.abs().square().sum(-1)` — квадраты модулей, сложенные по 128 координатам. Для каждой частоты `frequency` от 0 до 96
$$\mathtt{energy}[\mathtt{output}, \mathtt{frequency}] = \Bigl\lVert \sum_{\mathtt{subgroup}=0}^{96} \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}]\, \mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97} \Bigr\rVert^2;$$
у комплексного вектора $\lVert \cdot \rVert^2$ — сумма квадратов модулей координат.

    Число $\mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97} = \cos(2\pi\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97) + \mathrm{i} \sin(2\pi\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97)$ — точка единичной окружности. С каждым шагом `subgroup` она поворачивается на угол $2\pi\,\mathtt{frequency} / 97$ и за 97 шагов делает `frequency` оборотов, поэтому остаток по 97 ей не важен: $\mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency}} = 1$. Это волна частоты `frequency`. Волна суммы — произведение волн слагаемых, и так как $q \equiv \mathtt{quotient} + c \pmod{97}$,
$$\mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot q / 97} = \mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{quotient} / 97} \cdot \mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot c / 97}:$$
волны — координаты сложения.

    Волны разных частот ортогональны. Для двух чисел из $0, \dots, 96$
$$\sum_{\mathtt{frequency}=0}^{96} \mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot (\mathtt{subgroup} - \mathtt{subgroup}') / 97} = \begin{cases} 97, & \mathtt{subgroup} = \mathtt{subgroup}', \\ 0 & \text{иначе}, \end{cases}$$
и так же по `subgroup` при двух частотах `frequency`, `frequency′`. При равенстве все 97 слагаемых равны 1. Иначе это геометрическая прогрессия со знаменателем $\mathrm{e}^{2\pi\mathrm{i}(\mathtt{subgroup} - \mathtt{subgroup}')/97} \ne 1$ (разность от $-96$ до 96 и не 0), и её сумма $\bigl(\mathrm{e}^{2\pi\mathrm{i}(\mathtt{subgroup} - \mathtt{subgroup}')} - 1\bigr) / \bigl(\mathrm{e}^{2\pi\mathrm{i}(\mathtt{subgroup} - \mathtt{subgroup}')/97} - 1\bigr)$ равна 0, потому что $\mathrm{e}^{2\pi\mathrm{i}(\mathtt{subgroup} - \mathtt{subgroup}')} = 1$.

    Отсюда энергия всех частот вместе. Раскроем квадрат модуля (векторы `centered` вещественны) и сложим по частотам:
$$\begin{aligned} &\sum_{\mathtt{frequency}=0}^{96} \mathtt{energy}[\mathtt{output}, \mathtt{frequency}] \\ &\quad = \sum_{\mathtt{subgroup},\ \mathtt{subgroup}'} \bigl\langle \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}],\ \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}'] \bigr\rangle \\ &\qquad\quad \cdot \sum_{\mathtt{frequency}=0}^{96} \mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot (\mathtt{subgroup} - \mathtt{subgroup}') / 97} \\ &\quad = 97 \sum_{\mathtt{subgroup}=0}^{96} \lVert \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] \rVert^2 \end{aligned}$$
— это $97 / 9312$ разброса между подгруппами (п. 10). Значит, доля частоты, `energy` делённая на сумму `energy` по частотам, — это часть разброса между подгруппами, которую несёт её волна. У частоты 0 энергия 0 по п. 9:
$$\mathtt{energy}[\mathtt{output}, 0] = \Bigl\lVert \sum_{\mathtt{subgroup}=0}^{96} \mathtt{centered}[\mathtt{group}][\mathtt{output}, \mathtt{subgroup}] \Bigr\rVert^2 = 0.$$

13. **POWERS_OF_5: характеры.** Для умножения нужен другой порядок подгрупп. Сначала на модуле 7. Будем умножать на 3 и брать остаток:
$$\begin{gathered} 3^0 = 1,\quad 3^1 = 3,\quad 3^2 = 9 \equiv 2,\quad 3^3 \equiv 2 \cdot 3 = 6, \\ 3^4 \equiv 6 \cdot 3 = 18 \equiv 4,\quad 3^5 \equiv 4 \cdot 3 = 12 \equiv 5,\quad 3^6 \equiv 5 \cdot 3 = 15 \equiv 1. \end{gathered}$$
Ряд $1, 3, 2, 6, 4, 5$ содержит каждое ненулевое число по разу. Умножение на 3 переводит каждый член в следующий, а последний, $3^5$, в $3^6 \equiv 1$: получается $3, 2, 6, 4, 5, 1$ — тот же ряд, сдвинутый по кругу на одну позицию. В этом порядке умножение — сдвиг, а для сдвигов есть волны.

    С 97 то же с числом 5. `POWERS_OF_5[exponent]` $= 5^{\mathtt{exponent}} \bmod 97$ при `exponent` от 0 до 95: $1, 5, 25, 28, 43, 21, \dots$ Все 96 чисел разные и ненулевые — это прямой счёт, `len(set(POWERS_OF_5.tolist())) == 96`, — то есть это все числа $1, \dots, 96$, и $5^{96} \equiv 1$. Каждое ненулевое `subgroup` единственным образом равно `POWERS_OF_5[exponent]`, а умножение складывает показатели: $5^{\mathtt{exponent}} \cdot 5^{\mathtt{exponent}'} = 5^{\mathtt{exponent} + \mathtt{exponent}'}$, и так как $5^{96} \equiv 1$, по модулю 96. Характер частоты `frequency` — волна по показателю, $\mathtt{exponent} \mapsto \mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{exponent} / 96}$. Умножение числа на $5^{\mathtt{exponent}'}$ лишь умножает характер на $\mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{exponent}' / 96}$: характеры — координаты умножения, а $a/b$ — это $a$, умноженное на $b^{-1}$.

    `means[group][:, POWERS_OF_5]` переставляет подгруппы в порядке $5^0, 5^1, \dots, 5^{95}$; подгруппа 0 выпадает, 0 — не степень 5. В `spectrum(..., NONZERO)` поэтому при `exponent` от 0 до 95
$$\mathtt{values}[\mathtt{output}, \mathtt{exponent}] = \mathtt{means}[\mathtt{group}][\mathtt{output}, \mathtt{POWERS\_OF\_5}[\mathtt{exponent}]].$$
`spectrum` вычитает среднее этих 96 векторов — оно не равно `vector_sum / tasks`, в нём нет подгруппы 0 — и раскладывает по показателю с периодом 96:
$$\begin{aligned} \mathtt{energy}[\mathtt{output}, \mathtt{frequency}] = \Bigl\lVert \sum_{\mathtt{exponent}=0}^{95} \Bigl( &\mathtt{values}[\mathtt{output}, \mathtt{exponent}] \\ &- \frac{1}{96} \sum_{\mathtt{exponent}'=0}^{95} \mathtt{values}[\mathtt{output}, \mathtt{exponent}'] \Bigr) \\ &\cdot \mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{exponent} / 96} \Bigr\rVert^2. \end{aligned}$$
Всё сказанное в п. 12 о волнах верно и здесь, с 96 вместо 97 и `exponent` вместо `subgroup`.

14. **fold.** `spectrum` делит энергию каждой частоты на сумму энергий всех частот — доли `share` с суммой 1 — и передаёт их в `fold(share, period)`. Там `frequency` = 1, …, 48 и $\mathtt{mirror} = (\mathtt{period} - \mathtt{frequency}) \bmod \mathtt{period}$; к доле частоты прибавляется доля `mirror`, если `mirror` $\ne$ `frequency`.

    У зеркальной частоты та же энергия. Так как $\mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{subgroup}} = 1$,
$$\mathrm{e}^{-2\pi\mathrm{i}\,(97 - \mathtt{frequency}) \cdot \mathtt{subgroup} / 97} = \mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97},$$
и при вещественных `centered` сумма в `energy[output, 97 − frequency]` — комплексно сопряжённая к сумме в `energy[output, frequency]`, с теми же модулями. Вместе две частоты дают косинус и синус одной: $\cos(2\pi\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97) = \frac{1}{2}\bigl(\mathrm{e}^{2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97} + \mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97}\bigr)$, а синус — та же разность, делённая на $2\mathrm{i}$. С периодом 96 и `exponent` так же.

    При `period` = 97 пары $(1, 96), (2, 95), \dots, (48, 49)$ покрывают все ненулевые частоты по разу. При `period` = 96 пары $(1, 95), \dots, (47, 49)$, а частота 48 зеркальна сама себе, $96 - 48 = 48$, и берётся один раз: `torch.where` прибавляет 0. Частота 0 не берётся, её энергия 0 (п. 12). Поэтому 48 долей в сумме дают 1.

    Пример — `test_spectra_read_a_wave_and_a_character`: у `wave` 97 векторов из двух координат, $\cos(2\pi \cdot 5 \cdot \mathtt{subgroup} / 97)$ и $\sin(2\pi \cdot 5 \cdot \mathtt{subgroup} / 97)$. Их среднее 0 (п. 12, частоты 5 и 92 не 0). Косинус — половина волны частоты 5 плюс половина волны частоты $-5 \equiv 92$; по ортогональности (п. 12) его сумма с $\mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{subgroup} / 97}$ равна $97/2$ при `frequency` = 5 и 92 и 0 при остальных. У синуса так же, $97 / (2\mathrm{i})$ и $-97 / (2\mathrm{i})$. Энергии частот 5 и 92 — по $(97/2)^2 + (97/2)^2 = 97^2 / 2$, остальных — 0, доли — по $\frac{1}{2}$, и после `fold` у частоты 5 доля 1: `spectrum(wave, MODULUS)[4]` = 1, номер 4 — это частота 5.

15. **through: оценки.** `through(torch.cat(scores))` сначала вычитает из 97 оценок каждой задачи их среднее; дальше `scores` — центрированные оценки. На вероятности это не влияет: числитель и знаменатель softmax из начала статьи умножаются на одно и то же число, $\exp$ от минус среднего, а наибольшая оценка остаётся наибольшей. Общая энергия — сумма квадратов всех центрированных оценок:
$$\mathtt{total\_energy} = \sum_{\mathtt{task}} \sum_{\mathtt{candidate}=0}^{96} \mathtt{scores}[\mathtt{task}, \mathtt{candidate}]^2.$$

16. **mean_score.** `table()[0][::MODULUS, 3]` — столбец $q$ каждой 97-й строки таблицы. Строки идут по $a$ и $b$, а при них по $c$ от 0 до 96, поэтому каждая 97-я строка — с $c = 0$, и там $q = (x + 0) \bmod 97 = x$: так получается `quotient` каждого из $97 \cdot 96 = 9312$ сочетаний $(a, b)$. `scores.view(-1, MODULUS, MODULUS)` раскладывает оценки по $(a, b)$, $c$ и кандидату; `index_add_(0, quotient, ...)` складывает оценки всех $(a, b)$ с одним `quotient`, их 96, по одному $a = \mathtt{quotient} \cdot b \bmod 97$ на каждое $b$; деление на `NONZERO` = 96 даёт среднее:
$$\mathtt{mean\_score}[\mathtt{quotient}, c, \mathtt{candidate}] = \frac{1}{96} \sum_{\mathtt{task} \in D_{\mathtt{quotient},\,c}} \mathtt{scores}[\mathtt{task}, \mathtt{candidate}],$$
таблица $97 \times 97 \times 97$.

17. **waves и characters оценок.** При каждых $c$ и `candidate` `mean_score` — функция от `quotient`. Она раскладывается так же, как средние: по волнам `quotient` с периодом 97 и, через `mean_score[POWERS_OF_5]`, по характерам с периодом 96. Квадраты модулей складываются по всем $c$ и `candidate` и делятся на `total_energy`; для `waves`
$$\begin{aligned} \frac{96}{97} \cdot \frac{1}{\mathtt{total\_energy}} \sum_{c,\ \mathtt{candidate}} \Bigl| \sum_{\mathtt{quotient}=0}^{96} &\mathtt{mean\_score}[\mathtt{quotient}, c, \mathtt{candidate}] \\ &\cdot \mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{quotient} / 97} \Bigr|^2, \end{aligned}$$
для `characters`
$$\begin{aligned} \frac{1}{\mathtt{total\_energy}} \sum_{c,\ \mathtt{candidate}} \Bigl| \sum_{\mathtt{exponent}=0}^{95} &\mathtt{mean\_score}[\mathtt{POWERS\_OF\_5}[\mathtt{exponent}], c, \mathtt{candidate}] \\ &\cdot \mathrm{e}^{-2\pi\mathrm{i}\,\mathtt{frequency} \cdot \mathtt{exponent} / 96} \Bigr|^2, \end{aligned}$$
затем `fold`, как в п. 14.

    Откуда множители. Заменим оценки каждой задачи средним её $D_{\mathtt{quotient},\,c}$, `mean_score`. Как в п. 10, `total_energy` — энергия замены плюс сумма квадратов отклонений оценок от `mean_score`: перекрёстный член равен 0, потому что `mean_score` — среднее оценок по $D_{\mathtt{quotient},\,c}$. Энергия замены равна
$$96 \sum_{\mathtt{quotient},\ c,\ \mathtt{candidate}} \mathtt{mean\_score}[\mathtt{quotient}, c, \mathtt{candidate}]^2,$$
где 96 — число задач в $D_{\mathtt{quotient},\,c}$. По п. 12, с `quotient` вместо `subgroup`, при каждых $c$ и `candidate` сумма квадратов модулей по 97 частотам равна 97, умноженному на сумму квадратов `mean_score` по `quotient`. Поэтому энергия замены — это $\frac{96}{97}$ суммы по частотам: отсюда множитель $96/97$ у `waves`. У `characters` то же по 96 показателям, без `quotient` = 0: $96 / 96 = 1$.

    Частота 0 у `waves` — это $\sum_{\mathtt{quotient}} \mathtt{mean\_score}[\mathtt{quotient}, c, \mathtt{candidate}]$, 97, умноженное на среднее по `quotient`: часть `mean_score`, которая от `quotient` не зависит; у `characters` — то же по 96 ненулевым `quotient`. `fold` её не берёт. Остальные доли в сумме не больше энергии замены, делённой на `total_energy`, а та не больше 1. В конце обучения сумма `waves` — 0,945, `characters` — 0,934.

18. **clock.** `numbers` — числа 0, …, 96, и
$$\mathtt{candidate\_at\_distance}[\mathtt{quotient}, c, \mathtt{distance}] = (\mathtt{quotient} + c + \mathtt{distance}) \bmod 97$$
— кандидат на расстоянии `distance` от ответа $q = (\mathtt{quotient} + c) \bmod 97$ по кругу из 97 делений. `gather` берёт его оценку из `mean_score`, `.mean((0, 1))` усредняет по `quotient` и $c$:
$$\begin{aligned} &\mathtt{score\_at\_distance}[\mathtt{distance}] \\ &\quad = \frac{1}{97^2} \sum_{\mathtt{quotient},\ c} \mathtt{mean\_score}[\mathtt{quotient}, c, (\mathtt{quotient} + c + \mathtt{distance}) \bmod 97], \end{aligned}$$
$$\mathtt{clock} = \frac{\mathtt{tasks} \cdot \sum_{\mathtt{distance}=0}^{96} \mathtt{score\_at\_distance}[\mathtt{distance}]^2}{\mathtt{total\_energy}}.$$
`score_at_distance[0]` — средняя оценка правильного ответа, `score_at_distance[distance]` — кандидата, отстоящего от него на `distance` делений.

    Откуда `tasks`. `mean_score` — среднее по 96 задачам $D_{\mathtt{quotient},\,c}$, а сочетаний `quotient` и $c$ всего $97^2$, поэтому `score_at_distance[distance]` — среднее по всем $96 \cdot 97^2 = 903\,264$ задачам оценки кандидата на расстоянии `distance`. Заменим оценку каждой задачи для каждого кандидата `candidate` на $\mathtt{score\_at\_distance}[(\mathtt{candidate} - \mathtt{quotient} - c) \bmod 97]$. Когда `candidate` пробегает $0, \dots, 96$, $(\mathtt{candidate} - \mathtt{quotient} - c) \bmod 97$ пробегает те же 97 значений по разу, поэтому энергия замены
$$\begin{aligned} &\sum_{\mathtt{task}} \sum_{\mathtt{candidate}=0}^{96} \mathtt{score\_at\_distance}[(\mathtt{candidate} - \mathtt{quotient} - c) \bmod 97]^2 \\ &\quad = \mathtt{tasks} \cdot \sum_{\mathtt{distance}=0}^{96} \mathtt{score\_at\_distance}[\mathtt{distance}]^2, \end{aligned}$$
где `quotient` и $c$ — задачи `task`. Как в п. 10, `total_energy` — эта энергия плюс сумма квадратов отклонений оценок от `score_at_distance` их расстояния: перекрёстный член равен 0, потому что `score_at_distance[distance]` — среднее по всем задачам оценок на расстоянии `distance`. Поэтому `clock` лежит между 0 и 1. Если `clock` = 1, оценка кандидата зависит только от расстояния до ответа, как стрелка часов с 97 делениями; в конце обучения `clock` = 0,868.

19. **Результат.** `read` возвращает `result | through(...)`: для `quotient_at_b`, `quotient_at_c` и `answer_at_c` — `explained`, `waves` и `characters` по 9 выходам; и `waves`, `characters` по 48 долей и `clock` оценок. `train` добавляет к ним `update`, номер обновления, и дописывает в `history["readings"]`.
