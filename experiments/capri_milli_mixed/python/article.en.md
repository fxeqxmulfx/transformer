---
title: 'A transformer with weight decay solves $(a/b + c) \bmod 97$ on pairs it has never seen'
author: 'Mikhail Borisov · [mikhail.boriso2014@gmail.com](mailto:mikhail.boriso2014@gmail.com) · [github.com/fxeqxmulfx](https://github.com/fxeqxmulfx)'
---

The function $q = (a/b + c) \bmod 97$ of three numbers $a, c \in \{0, \dots, 96\}$ and $b \in \{1, \dots, 96\}$, where division is multiplication by the inverse modulo 97, is $97 \cdot 96 \cdot 97 = 903\,264$ tasks. It generalizes the task of the OpenAI paper on grokking (Power et al., 2022, [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)): there a transformer of 2 layers of the same width 128 learns division $a/b \bmod 97$, a table of $97 \cdot 96 = 9\,312$ examples, from half of them; here a third number $c$ is added to the quotient, and there are 97 times as many tasks. Our transformer of 4 layers of width 128, $405\,664$ parameters in all, sees half of all the tasks, $451\,632$ tasks chosen at random, and recovers the function: at the end of training it solves $903\,256$ tasks out of $903\,264$. The unseen tasks are two different tests. In the held-out ones, $403\,632$ tasks, the triple $(a, b, c)$ is new, but its pair $(a/b, c)$ occurred in training, at least 33 times with other $a$ and $b$: the network has already seen that this quotient plus this $c$ gives $q$. The hidden ones, $48\,000$ tasks, are 500 pairs $(a/b, c)$ all of whose 96 tasks were removed from training in advance, before the random choice: both the quotient and $c$ occur in training, but never together, so the answer cannot be taken from training; it has to be computed. This is the strictest test. There are no mistakes on training or on the hidden pairs; all 8 mistakes are among the held-out tasks. Training takes $441\,047$ steps of 2048 tasks, about 7.5 minutes on one GPU, and the hidden pairs give way last: up to 150 thousand steps the accuracy on them is about 2%, by 171 thousand it is 99%.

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

**The tasks.** All tasks, the operands and the answer:

$$\begin{gathered} D = \Bigl\{(a, b, c, q):\ a, c \in \{0, \dots, 96\},\ b \in \{1, \dots, 96\},\ q = \Bigl(\frac{a}{b} + c\Bigr) \bmod 97\Bigr\}, \\[4pt] |D| = 97 \cdot 96 \cdot 97 = 903\,264. \end{gathered}$$

The tasks of one pair, a quotient $x$ and a shift $c$:

$$D_{x,c} = \Bigl\{(a, b, c, q) \in D : \frac{a}{b} \bmod 97 = x\Bigr\},\qquad (x, c) \in \mathbb{Z}_{97}^2,\qquad |\mathbb{Z}_{97}^2| = 9\,409.$$

The condition $\frac{a}{b} \bmod 97 = x$ is the congruence $\frac{a}{b} \equiv x \pmod{97}$. Multiplying it by $b$ gives $a$; adding $c$ gives the answer:

$$\begin{gathered} \frac{a}{b} \equiv x \pmod{97} \iff a\,b^{-1}\,b \equiv x\,b \pmod{97} \iff a = x\,b \bmod 97, \\[4pt] q = \Bigl(\frac{a}{b} + c\Bigr) \bmod 97 \implies q \equiv \frac{a}{b} + c \equiv x + c \pmod{97} \implies q = (x + c) \bmod 97. \end{gathered}$$

Division by $b$ is multiplication by $b^{-1}$, which exists because $b \neq 0$ and 97 is prime. Since $b^{-1}\,b \equiv 1$, the factor $b$ cancels. The way back is multiplication by $b^{-1}$.

In a task $(a, b, c, q) \in D_{x,c}$ the shift $c$ is given by the index, and these two lines express $a$ and $q$ through $b$. Conversely, for every $b \in \{1, \dots, 96\}$ the task $(x b \bmod 97,\ b,\ c,\ (x + c) \bmod 97)$ lies in $D_{x,c}$: the way back along the first line gives $\frac{a}{b} \equiv x$, and the second line gives its $q$. Different $b$ give different tasks, so

$$D_{x,c} = \bigl\{(x b \bmod 97,\ b,\ c,\ (x + c) \bmod 97) : b \in \{1, \dots, 96\}\bigr\},\qquad |D_{x,c}| = 96.$$

A task $(a, b, c, q) \in D$ lies in $D_{x',c'}$ if and only if $x' = \frac{a}{b} \bmod 97$ and $c' = c$, that is, in exactly one of these sets. So

$$D = \bigsqcup_{(x, c) \in \mathbb{Z}_{97}^2} D_{x,c},\qquad |D| = 9\,409 \cdot 96 = 903\,264.$$

**The split.** Choose 500 pairs $(x_1, c_1), \dots, (x_{500}, c_{500}) \in \mathbb{Z}_{97}^2$ at random without replacement: each next one uniformly among those not yet chosen. The hidden pairs:

$$H = \{(x_1, c_1), \dots, (x_{500}, c_{500})\},\qquad |H| = 500.$$

We hide all tasks of the pairs in $H$:

$$D_{\mathrm{hidden}} = \Bigl\{(a, b, c, q) \in D : \Bigl(\frac{a}{b} \bmod 97,\ c\Bigr) \in H\Bigr\} = \bigsqcup_{(x, c) \in H} D_{x,c}.$$

From the other $855\,264$ tasks $D \setminus D_{\mathrm{hidden}}$ we choose, in the same way, at random without replacement, half of $|D|$: $\omega_1, \dots, \omega_{451\,632}$. They are the training set; the rest is held out:

$$D_{\mathrm{train}} = \{\omega_1, \dots, \omega_{451\,632}\},\qquad D_{\mathrm{held}} = D \setminus (D_{\mathrm{train}} \sqcup D_{\mathrm{hidden}}).$$

In total

$$D = D_{\mathrm{train}} \sqcup D_{\mathrm{held}} \sqcup D_{\mathrm{hidden}},\qquad 903\,264 = 451\,632 + 403\,632 + 48\,000.$$

The test is $D_{\mathrm{held}} \sqcup D_{\mathrm{hidden}}$, the same size as the training set.

A training batch is 2048 tasks from $D_{\mathrm{train}}$, drawn uniformly with replacement. Accuracy is measured separately on $D_{\mathrm{train}}$, $D_{\mathrm{held}}$ and $D_{\mathrm{hidden}}$.

**Embeddings.** A transformer works with vectors, not numbers. A function $e$ turns a number into a vector. It is given by a table $E$ with rows $E_0, \dots, E_{96}$: $e(n)$ is row $n$, normalized so that the mean square of its coordinates is almost 1.

$$\begin{gathered} E = \begin{pmatrix} E_0 \\ E_1 \\ \vdots \\ E_{96} \end{pmatrix} \in \mathbb{R}^{97 \times 128},\qquad 97 \cdot 128 = 12\,416\ \text{parameters}, \\[4pt] e : \{0, \dots, 96\} \to \mathbb{R}^{128},\qquad e(n) = \frac{E_n}{\sqrt{\frac{1}{128}\lVert E_n \rVert^2 + 10^{-5}}}. \end{gathered}$$

The vector $e(n)$ is the *embedding* of the number $n$. There is one function for all numbers: the same $e$ maps $a$, $b$, $c$ and the candidates for the answer $q$. Before entering the transformer, each operand goes through $e$:

$$(a, b, c) \mapsto \bigl(e(a), e(b), e(c)\bigr),$$

for example $(68, 52, 1) \mapsto \bigl(e(68), e(52), e(1)\bigr)$. At the start, all $97 \cdot 128$ coordinates of $E$ are independent and Gaussian, with mean 0 and standard deviation $1/\sqrt{128}$:

$$\text{each coordinate of } E \sim \mathcal{N}\Bigl(0, \frac{1}{128}\Bigr).$$

From then on, training changes $E$.

**Weights.** The transformer is a function $f_W$, where $W$ is the set of all its weights. It takes three embeddings and returns three vectors, one per position:

$$f_W : (\mathbb{R}^{128})^3 \to (\mathbb{R}^{128})^3,\qquad \bigl(e(a), e(b), e(c)\bigr) \mapsto (h_a, h_b, h_c).$$

A position sees only itself and the earlier ones: $h_a$ depends on $e(a)$, $h_b$ on $e(a), e(b)$, and only $h_c$ on all three operands.

**Answer and loss.** The last output $h_c$ is multiplied by the matrix whose columns are the embeddings of all numbers, and each candidate for the answer gets a score:

$$z = h_c\, \bigl(e(0)\ \ e(1)\ \cdots\ e(96)\bigr) \in \mathbb{R}^{97},\qquad z_n = \langle h_c, e(n) \rangle,\quad n \in \{0, \dots, 96\}.$$

Softmax turns the scores into probabilities:

$$p_n = \frac{\exp z_n}{\sum_{n'=0}^{96} \exp z_{n'}}.$$

The loss on a task is minus the log of the probability of the right answer:

$$\ell(a, b, c, q) = -\log p_q.$$

Training reduces its mean over the batch. The model's answer is the candidate with the largest score, $\arg\max_n z_n$.

**Why $a/b$.** Above we found $q = (x + c) \bmod 97$ with $x = \frac{a}{b} \bmod 97$: the answer depends on $a$ and $b$ only through the quotient, so $a/b$ is the only intermediate quantity on the way to the answer, and below we look at where the network writes it and how the scores $z_n$ depend on it.

**Waves.** Place the numbers $0, \dots, 96$ around a circle, like the marks on a clock face: the number $a/b$ sits at the angle $\frac{2\pi}{97} \cdot \frac{a}{b}$. The wave of frequency $k$ is the same point, only with an angle $k$ times larger:

$$\frac{a}{b} \mapsto \Bigl(\cos\Bigl(\frac{2\pi k}{97} \cdot \frac{a}{b}\Bigr),\ \sin\Bigl(\frac{2\pi k}{97} \cdot \frac{a}{b}\Bigr)\Bigr).$$

**Characters** are the same thing, only for multiplication. To turn multiplication into addition, we need logarithms. Modulo 97 they exist: the powers $5^0, 5^1, \dots, 5^{95}$, that is $1, 5, 25, 28, \dots$, run through all nonzero numbers exactly once. Not every base will do: the powers of 2 and of 3 return to 1 after only 48 steps and cover only half of the numbers, while 5 is the smallest base that covers all 96. Such a number is called a primitive root; modulo 97 there are 32 of them, and any of them would do: the choice changes only the numbering of the characters. So every $a/b \ne 0$ has a "logarithm" $t$: $a/b = 5^t \bmod 97$. A character is a wave in the logarithm:

$$\frac{a}{b} = 5^t \mapsto \Bigl(\cos\frac{2\pi k t}{96},\ \sin\frac{2\pi k t}{96}\Bigr).$$

**The clock.** The simplest way for the network to answer is to make a candidate's score depend only on how far it is from the answer around the circle: $z_n = F((n - q) \bmod 97)$ with one function $F$ for all tasks. Then all tasks share the same clock face of scores, only rotated so that $q$ is at the top, and if $F$ is largest at zero, the answer is right. The share of the clock is the part of the scores, minus their mean over the candidates, that is built this way.

![Where $a/b$ and $q$ are written. Rows from top to bottom: characters of $a/b$ at $b$, characters of $a/b$ at $c$, waves of $a/b$ at $c$, waves of $q$ at $c$. Left: at the end of training, how the `explained` of each snapshot splits over the frequencies $k$; the snapshots are labeled as in the code, from `table`, $h^{(0)}$, to `feed_forward4`, $h^{(8)}$. Right: over training, the share of the whole vector in the 6 largest characters or the 8 largest waves.](../runs/python/article/en/where.pdf){#fig:where width=100%}

![Top: accuracy on the three sets over training. Bottom: shares of the scores: the clock, the 4 largest waves of $a/b$ and the 6 largest characters of $a/b$.](../runs/python/article/en/accuracy.pdf){#fig:accuracy width=100%}

![The share of each of the 48 waves of $a/b$ (left) and of the 48 characters of $a/b$ (right) in the scores $z_n$ over training. The scale is the square root of the share, so that small shares show.](../runs/python/article/en/frequencies.pdf){#fig:frequencies width=100%}

\FloatBarrier

**Code** (`two_bases.py`):

```{.python include="two_bases.py"}
```
