---
title: 'Трансформер с weight decay решает $(a/b + c) \bmod 97$ на парах, которых не видел'
---

$$\forall a, c \in \{0, \dots, 96\}\ \ \forall b \in \{1, \dots, 96\}\ \ \exists!\, q \in \{0, \dots, 96\}:\ \left(\frac{a}{b} + c\right) \bmod 97 = q$$

```python
def check_division_plus_97():
    p = 97

    for a in range(p):
        for b in range(1, p):
            for c in range(p):
                solutions = 0
                for q in range(p):
                    # (a / b + c) mod p = q  ⇔  q − c ≡ a / b  ⇔  b · (q − c) ≡ a  (mod p)
                    if (b * (q - c)) % p == a:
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

**Разбиение.** Выберем случайно, без возвращения, 500 пар $h_1, \dots, h_{500} \in \mathbb{Z}_{97}^2$: каждая следующая — равновероятно из ещё не выбранных. Скрытые пары:

$$H = \{h_1, \dots, h_{500}\},\qquad |H| = 500.$$

Все четвёрки пар из $H$ прячем:

$$D_{\mathrm{hidden}} = \Bigl\{(a, b, c, q) \in D : \Bigl(\frac{a}{b} \bmod 97,\ c\Bigr) \in H\Bigr\} = \bigsqcup_{(x, c) \in H} D_{x,c}.$$

Из остальных $855\,264$ четвёрок $D \setminus D_{\mathrm{hidden}}$ так же выберем случайно, без возвращения, половину $|D|$: $d_1, \dots, d_{451\,632}$. Обучение — они, отложенные — остаток:

$$D_{\mathrm{train}} = \{d_1, \dots, d_{451\,632}\},\qquad D_{\mathrm{held}} = D \setminus (D_{\mathrm{train}} \sqcup D_{\mathrm{hidden}}).$$

Итого

$$D = D_{\mathrm{train}} \sqcup D_{\mathrm{held}} \sqcup D_{\mathrm{hidden}},\qquad 903\,264 = 451\,632 + 403\,632 + 48\,000.$$

Тест — $D_{\mathrm{held}} \sqcup D_{\mathrm{hidden}}$, по размеру как обучение.

Пакет обучения — 2048 четвёрок из $D_{\mathrm{train}}$, равномерно с возвращением. Точность считается отдельно на $D_{\mathrm{train}}$, $D_{\mathrm{held}}$ и $D_{\mathrm{hidden}}$.

**Эмбеддинги.** Трансформер работает с векторами, а не с числами. Число в вектор переводит функция $e$. Её задаёт таблица $E$ со строками $E_0, \dots, E_{96}$: $e(n)$ — строка $n$, нормированная так, что средний квадрат её координат почти 1.

$$\begin{gathered} E = \begin{pmatrix} E_0 \\ E_1 \\ \vdots \\ E_{96} \end{pmatrix} \in \mathbb{R}^{97 \times 128},\qquad 97 \cdot 128 = 12\,416\ \text{параметров}, \\[4pt] e : \{0, \dots, 96\} \to \mathbb{R}^{128},\qquad e(n) = \frac{E_n}{\sqrt{\frac{1}{128}\lVert E_n \rVert^2 + 10^{-5}}}. \end{gathered}$$

Вектор $e(n)$ — *эмбеддинг* (embedding) числа $n$. Функция одна на все числа: $a$, $b$, $c$ и кандидаты в ответ $q$ переводит одна и та же $e$. Перед подачей в трансформер к каждому операнду применяется $e$:

$$(a, b, c) \mapsto \bigl(e(a), e(b), e(c)\bigr),$$

например $(68, 52, 1) \mapsto \bigl(e(68), e(52), e(1)\bigr)$. В начале координаты $E$ независимы и гауссовы, со средним 0 и стандартным отклонением $1/\sqrt{128}$:

$$E_{n,i} \sim \mathcal{N}\Bigl(0, \frac{1}{128}\Bigr),\qquad n \in \{0, \dots, 96\},\quad i \in \{1, \dots, 128\}.$$

Дальше $E$ меняет обучение.

**Веса.** Трансформер — функция $f_W$, где $W$ — набор всех его весов. Она принимает три эмбеддинга и выдаёт три вектора, по одному на позицию:

$$f_W : (\mathbb{R}^{128})^3 \to (\mathbb{R}^{128})^3,\qquad \bigl(e(a), e(b), e(c)\bigr) \mapsto (h_a, h_b, h_c).$$

Позиция видит только себя и предыдущие: $h_a$ зависит от $e(a)$, $h_b$ — от $e(a), e(b)$, и только $h_c$ — от всех трёх операндов.

**Ответ и потеря.** Последний выход $h_c$ умножается на матрицу, столбцы которой — эмбеддинги всех чисел, и каждый кандидат в ответ получает оценку:

$$z = h_c\, \bigl(e(0)\ \ e(1)\ \cdots\ e(96)\bigr) \in \mathbb{R}^{97},\qquad z_n = \langle h_c, e(n) \rangle,\quad n \in \{0, \dots, 96\}.$$

Softmax переводит оценки в вероятности:

$$p_n = \frac{\exp z_n}{\sum_{m=0}^{96} \exp z_m}.$$

Потеря на четвёрке — минус логарифм вероятности правильного ответа:

$$\ell(a, b, c, q) = -\log p_q.$$

Обучение уменьшает её среднее по пакету. Ответ модели — кандидат с наибольшей оценкой, $\arg\max_n z_n$.

**Код** (`two_bases.py`):

```{.python include="two_bases.py"}
```
