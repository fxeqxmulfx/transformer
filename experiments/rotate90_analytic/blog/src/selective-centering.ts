import type { Article } from "./articles.ts";
import definitions from "../../../../src/Transformer/CapriRL/Selective/Defs.lean?url&no-inline";
import advantages from "../../../../src/Transformer/CapriRL/Selective/Basic.lean?url&no-inline";
import objective from "../../../../src/Transformer/CapriRL/Selective/Objective.lean?url&no-inline";
import curvature from "../../../../src/Transformer/CapriRL/Selective/Curvature.lean?url&no-inline";
import replay from "../../../capri_group_replay/src/replay.rs?url&no-inline";
import decoder from "../../../capri_group_replay/examples/transformer/README.md?url&no-inline";
import exploration from "../../../capri_group_replay/examples/transformer/length/README.md?url&no-inline";

function article(russian: boolean): Article {
  const words = (english: string, translation: string) => russian ? translation : english;
  return {
    id: "capri-rl-v2",
    title: words("Capri-RL v2. Which branches need score centering?", "Capri-RL v2. На каких ветвях центрировать скор?"),
    lead: words(
      "A model tried 11, 10, 00 and 00. Only 11 worked. Suppose the first bit is already 0. Why can replaying these answers push the second bit harder and harder toward 1?",
      "Модель выдала 11, 10, 00 и 00. Награду получил только ответ 11. Допустим, первый бит уже равен 0. Почему при повторном обучении на этой четвёрке второй бит всё сильнее тянет к единице?"),
    topic: "methods",
    createdAt: "2026-12-29T18:05:00Z",
    updatedAt: "2026-12-29T18:05:00Z",
    minutes: 10,
    sections: [
      {
        title: "TL;DR",
        paragraphs: [
          words(
            "Our proposal for Capri-RL v2 combines a leave-one-out reward baseline (RLOO) with selective score centering. Add up the advantages of the answers that reached a prefix. For a negative sum, freeze the distribution in the score gradient. Everywhere else, let it move. This removes positive curvature from the fixed-group objective in logits while preserving the first gradient.",
            "В предлагаемом Capri-RL v2 каждый ответ сравниваем с остальными (RLOO), а скор центрируем выборочно. Сложите преимущества ответов, прошедших через один префикс. При отрицательной сумме заморозьте распределение в градиенте скора. В остальных случаях оставьте его текущим. Для фиксированной группы так исчезает положительная кривизна цели по логитам и сохраняется первый градиент."),
          words(
            "On a small decoder this raised the mean probability of the correct four-bit answer from 46.43% with full centering to 51.32%. Only 43 of 2,048 runs reached 50% on every training prompt.",
            "На маленьком декодере средняя вероятность верного четырёхбитного ответа выросла с 46,43% при полном центрировании до 51,32%. Только в 43 запусках из 2 048 она достигла 50% на каждом обучающем запросе."),
        ],
        relatedArticle: "capri-rl",
      },
      {
        title: words("Four answers, two branches", "Четыре ответа, две ветви"),
        paragraphs: [
          words(
            "Suppose the only winning answer is 11. Start with a fair coin at each fork. Keep the four draws above, counting both copies of 00. How much better did each answer do than its three neighbours?",
            "Пусть выигрывает только 11. В каждой развилке подбрасываем честную монету. Сохраним четыре выпавших ответа, включая обе копии 00. Насколько каждый ответ лучше трёх остальных?"),
          words(
            "The winner got 1 and its neighbours averaged 0. Each loser got 0 and its neighbours averaged 1/3. Double the differences to keep the scale of Capri-RL. In draw order the advantages are 2, −2/3, −2/3, −2/3. Their sum is zero.",
            "Победитель получил 1, среднее у соседей равно 0. У каждого проигравшего награда 0, у соседей в среднем 1/3. Удвоим разность, чтобы сохранить масштаб Capri-RL. В порядке генерации получаем преимущества 2, −2/3, −2/3, −2/3. В сумме ноль."),
          words(
            "Now cover the second bit. The answers starting with 1 carry 2 − 2/3 = 4/3 between them. The two starting with 0 carry −4/3. Divide both sums by four because we average over the original draws. We will call this signed weight M. On the two branches M is +1/3 and −1/3.",
            "Теперь закройте второй бит. Ответы, начавшиеся с 1, вместе набрали 2 − 2/3 = 4/3. Два ответа, начавшиеся с 0, набрали −4/3. Делим обе суммы на четыре, ведь мы усредняем по исходной группе. Обозначим этот вес со знаком через M. На двух ветвях M равен +1/3 и −1/3."),
          words(
            "Uncover the second bit. At each prefix, separate the weight going to the next 0 from the weight going to the next 1. Call the two columns b(0) and b(1). For instance, after 1, only 10 contributes to b(0), giving (−2/3)/4 = −1/6.",
            "Откройте второй бит. У каждого префикса разделим вес между продолжениями 0 и 1. Назовём эти столбцы b(0) и b(1). Например, после 1 в столбец b(0) попадает только ответ 10, откуда (−2/3)/4 = −1/6."),
        ],
        table: {
          caption: words("Read across a row to add up the next-token weights.", "Сложите веса продолжений в каждой строке."),
          headings: [words("Prefix", "Префикс"), words("Draws", "Ответы"), "b(0)", "b(1)", "M"],
          rows: [
            [words("Root", "Корень"), "11, 10, 00, 00", "−1/3", "+1/3", "0"],
            ["1", "11, 10", "−1/6", "+1/2", "+1/3"],
            ["0", "00, 00", "−1/3", "0", "−1/3"],
          ],
        },
        closingParagraphs: [
          words(
            "For K ≥ 2 independent answers to one prompt, let Rᵢ be reward i and R̄ the group mean. The other answers earned K R̄ − Rᵢ in total. So Aᵢ = 2(Rᵢ − (K R̄ − Rᵢ)/(K − 1)) = 2K(Rᵢ − R̄)/(K − 1). This is the REINFORCE leave-one-out (RLOO) advantage scaled by two. With rewards in [0, 1], both the reward and the other answers’ mean lie in that interval, hence |Aᵢ| ≤ 2.",
            "Для K ≥ 2 независимых ответов на один запрос обозначим награду ответа i через Rᵢ, среднее по группе через R̄. Сумма остальных наград равна K R̄ − Rᵢ. Тогда Aᵢ = 2(Rᵢ − (K R̄ − Rᵢ)/(K − 1)) = 2K(Rᵢ − R̄)/(K − 1). Это преимущество REINFORCE leave-one-out (RLOO) с множителем два. Если награды лежат в [0, 1], то и среднее остальных лежит там же, поэтому |Aᵢ| ≤ 2."),
          words(
            "Use Aᵢ on every generated token, summing over positions. For a prefix h, including the prompt, let I be the indices that reach h and have a next token. Add Aᵢ/K to b(a) whenever that token is a. Summing the columns counts each visit once, so M = Σₐ b(a) = Σ(i∈I) Aᵢ/K = 2(Σ(i∈I) Rᵢ − |I| R̄)/(K − 1). A visited branch has negative weight exactly when its average reward falls below the group mean.",
            "Каждому сгенерированному токену даём Aᵢ и суммируем по позициям. Для префикса h вместе с запросом соберём в I номера ответов, у которых после h есть следующий токен. Если это a, прибавим Aᵢ/K к b(a). При сложении столбцов каждый такой ответ учтён один раз, так что M = Σₐ b(a) = Σ(i∈I) Aᵢ/K = 2(Σ(i∈I) Rᵢ − |I| R̄)/(K − 1). Вес посещённой ветви отрицателен ровно тогда, когда средняя награда на ней ниже средней по группе."),
          words(
            "At a prefix shared by all K draws, the sum of rewards is K R̄, so M vanishes. Look at the first row again. Can a zero total still favour one bit?",
            "На общем для всех K ответов префиксе сумма наград равна K R̄, и M обращается в ноль. Посмотрите ещё раз на первую строку. Может ли нулевая сумма всё же дать перевес одному из битов?"),
        ],
        sources: [
          { label: words("Lean · definitions of the three objectives", "Lean · определения трёх целевых функций"), href: definitions },
          { label: words("Lean · RLOO, shared_prefix_push and four_answers", "Lean · RLOO, общий префикс и пример four_answers"), href: advantages },
        ],
      },
      {
        title: words("Move one logit", "Сдвинем один логит"),
        paragraphs: [
          words(
            "Hold the logit of 0 at zero. Move the logit z of 1 from 0 to ln 4. The odds of 1 change from 1 to 4, so its probability p = exp(z)/(1 + exp(z)) rises from 1/2 to 4/5. The probability q that generated the data stays at 1/2. We freeze the draws and rewards too.",
            "Оставим логит нуля равным нулю. Сдвинем логит z единицы от 0 до ln 4. Отношение вероятностей единицы и нуля вырастет с 1 до 4, так что вероятность единицы p = exp(z)/(1 + exp(z)) поднимется с 1/2 до 4/5. Вероятность q, с которой мы генерировали ответы, останется равной 1/2. Сами ответы и награды тоже зафиксируем."),
          words(
            "The ordinary score of a token is its current log probability. We maximize the weighted sum J = b(1) ln p + b(0) ln(1 − p). Both logs contain −ln(1 + exp(z)), and only the first has an extra z. Thus J = b(1) z − M ln(1 + exp(z)). Its slope is b(1) − M p, since the derivative of the logarithm here is exp(z)/(1 + exp(z)).",
            "Обычный скор токена — логарифм его текущей вероятности. Максимизируем взвешенную сумму J = b(1) ln p + b(0) ln(1 − p). В обоих логарифмах есть слагаемое −ln(1 + exp(z)), и только в первом добавляется z. Значит, J = b(1) z − M ln(1 + exp(z)). Производная логарифма здесь равна exp(z)/(1 + exp(z)), поэтому наклон равен b(1) − M p."),
          words(
            "At the root that leaves +1/3, even after many updates. After 0 we get 0 − (−1/3)p = p/3. The slope grows from 1/6 to 4/15 as 1 becomes more likely. Both sampled zeros lost. Lowering their log probability rewards a switch to 01 even though 01 also loses. This is a push on the second bit conditional on the first being 0.",
            "В корне остаётся +1/3 даже после многих обновлений. После 0 получаем 0 − (−1/3)p = p/3. Чем вероятнее единица, тем больше наклон. Он растёт с 1/6 до 4/15. Оба выпавших нуля проиграли. Уменьшая их логарифмическую вероятность, мы поощряем переход к 01, хотя он тоже проигрывает. Речь именно о втором бите при условии, что первый уже равен 0."),
          words(
            "How could we keep that slope at 1/6? Subtract the old policy’s average current score, q ln p + (1 − q) ln(1 − p), from each token score. This average equals q z − ln(1 + exp(z)). The two log terms cancel in the weighted sum, leaving (b(1) − M q) z. This is full score centering.",
            "Как удержать наклон на уровне 1/6? Из скора каждого токена вычтем средний текущий скор по старой политике, q ln p + (1 − q) ln(1 − p). Это среднее равно q z − ln(1 + exp(z)). В сумме с весами логарифмы сократятся, останется (b(1) − M q) z. Так работает полное центрирование скора."),
          words(
            "Try the same move after 1. The ordinary slope falls from 1/2 − (1/3)(1/2) = 1/3 to 1/2 − (1/3)(4/5) = 7/30. Full centering would keep pushing at 1/3. We would like to keep that natural slowdown. So v2 centers the entire row exactly when M < 0, even if individual advantages in the row have different signs.",
            "А теперь сдвиньте логит после 1. Обычный наклон падает с 1/2 − (1/3)(1/2) = 1/3 до 1/2 − (1/3)(4/5) = 7/30. Полное центрирование сохранило бы наклон 1/3. Мы хотим оставить это естественное замедление. Поэтому v2 центрирует всю строку ровно при M < 0, даже если в строке встречаются преимущества разных знаков."),
          words(
            "Set z to zero, then to ln 4. Switch branches without moving the slider. The green curve shows the change in the chosen objective since sampling. Its slope is the update direction and magnitude before multiplying by the step size.",
            "Поставьте z сначала в ноль, затем в ln 4. Переключайте ветви, оставив ползунок на месте. Зелёная линия показывает изменение выбранной цели с момента генерации. Наклон задаёт направление и величину обновления до умножения на размер шага."),
        ],
        selectiveReplay: true,
        closingParagraphs: [
          words(
            "For a finite vocabulary use unit-temperature softmax, pₐ = exp(zₐ)/Σⱼ exp(zⱼ). Write L = ln Σⱼ exp(zⱼ). Every log probability is zₐ − L, so J = Σₐ b(a) zₐ − M L. Differentiating L in coordinate a gives pₐ. Centering subtracts M(Σₐ qₐ zₐ − L), with q fixed at sampling.",
            "Для конечного словаря возьмём softmax с температурой один, pₐ = exp(zₐ)/Σⱼ exp(zⱼ). Обозначим L = ln Σⱼ exp(zⱼ). Каждый логарифм вероятности равен zₐ − L, поэтому J = Σₐ b(a) zₐ − M L. Производная L по координате a равна pₐ. При центрировании вычитаем M(Σₐ qₐ zₐ − L), где q зафиксировано при генерации."),
          words(
            "The whole rule fits in one gradient, b − M r. Take r = q if M < 0 and r = p otherwise. At sampling p = q, so all three rules take the same first gradient on the same group. They can part ways on the second pass.",
            "Всё правило помещается в один градиент b − M r. Берём r = q при M < 0 и r = p в остальных случаях. При генерации p = q, поэтому на одной и той же группе первый градиент у всех трёх правил совпадает. Различия возможны со второго прохода."),
        ],
        sources: [
          { label: words("Rust · accumulating the weights and choosing the reference", "Rust · подсчёт весов и выбор распределения"), href: replay },
        ],
      },
      {
        title: words("Where the KL penalty comes from", "Откуда берётся штраф KL"),
        paragraphs: [
          words(
            "After 0 the green line touches the ordinary curve at z = 0. What is the gap at ln 4? We can measure it without taking a derivative.",
            "После 0 зелёная прямая касается обычной кривой в точке z = 0. Каково расстояние между ними по вертикали при ln 4? Его можно найти без производных."),
          words(
            "Let Δ mean the change from the sampling logits to the current ones. Call the fully centered objective C. Centering subtracts M Σₐ qₐ ln pₐ from J. At sampling it subtracted M Σₐ qₐ ln qₐ. Taking the difference gives ΔC = ΔJ + M Σₐ qₐ ln(qₐ/pₐ). The sum is the KL divergence D(q ‖ p), averaged under the policy that drew the answers.",
            "Обозначим через Δ изменение от логитов при генерации до текущих. Обозначим цель с полным центрированием через C. При центрировании из J вычитается M Σₐ qₐ ln pₐ. В точке генерации вычиталось M Σₐ qₐ ln qₐ. Берём разность и получаем ΔC = ΔJ + M Σₐ qₐ ln(qₐ/pₐ). Сумма — это расхождение Кульбака — Лейблера D(q ‖ p). Усредняем по политике, которая породила ответы."),
          words(
            "Here D = (ln(5/8) + ln(5/2))/2 = ln(5/4). Multiply by 1/3 to get the gap, about 0.0744. On the positive branch the same correction would raise the objective. That is the branch where v2 leaves J alone.",
            "Здесь D = (ln(5/8) + ln(5/2))/2 = ln(5/4). Умножаем на 1/3 и получаем зазор примерно 0,0744. На положительной ветви та же поправка повысила бы цель. Там v2 оставляет J без изменений."),
          words(
            "Write Jᵥ₂ for the sum of the selected objectives over prefixes h. Each negative M contributes −|M|D and every other prefix contributes zero correction. Adding the rows gives the exact identity",
            "Пусть Jᵥ₂ — сумма выбранных целей по префиксам h. Каждый отрицательный M даёт поправку −|M|D, на остальных префиксах поправка нулевая. Складываем строки и получаем точное равенство"),
        ],
        equation: "ΔJᵥ₂ = Σₕ ΔJₕ − Σₕ max(−Mₕ, 0) D(qₕ ‖ pₕ)",
        closingParagraphs: [
          words(
            "This penalty is already in the centered score. Adding it again doubles the correction. It compares conditional next-token distributions at sampled prefixes. Its coefficient comes from the group and stays fixed on every replay pass.",
            "Этот штраф уже входит в центрированный скор. Если добавить его ещё раз, поправка удвоится. Сравниваются условные распределения следующего токена на посещённых префиксах. Коэффициент определяет сама группа, и при повторных проходах он остаётся постоянным."),
        ],
      },
      {
        title: words("How much curvature remains?", "Сколько кривизны осталось?"),
        paragraphs: [
          words(
            "At the fair coin, how fast is the slope changing? Differentiating p gives exp(z)/(1 + exp(z))² = p(1 − p). So the ordinary second derivative is −M p(1 − p). At p = 1/2 this is +1/12 after 0 and −1/12 after 1. Full centering turns both into zero. Selective centering keeps −1/12.",
            "Как быстро меняется наклон в точке, где монета честная? Производная p равна exp(z)/(1 + exp(z))² = p(1 − p). Значит, вторая производная обычной цели равна −M p(1 − p). При p = 1/2 это +1/12 после 0 и −1/12 после 1. Полное центрирование превращает обе величины в ноль. Выборочное сохраняет −1/12."),
          words(
            "Could some mixture of logits still bend upward? Pick a direction v and move every logit zₐ by t vₐ. Differentiating the softmax quotient at t = 0 gives pₐ vₐ − pₐ Σⱼ pⱼ vⱼ = pₐ(vₐ − μ), where μ is the average direction under p. The frozen distribution has derivative zero.",
            "А если двигать несколько логитов сразу, может ли кривая загнуться вверх? Выберем направление v и сдвинем каждый логит zₐ на t vₐ. Дифференцируем дробь softmax по t в нуле и получаем pₐ vₐ − pₐ Σⱼ pⱼ vⱼ = pₐ(vₐ − μ), где μ — среднее компонент v по распределению p. У замороженного распределения производная нулевая."),
          words(
            "Differentiate the gradient b − M r and take its dot product with v. The second derivative is −max(M, 0) Σₐ pₐ vₐ(vₐ − μ). Replacing the first vₐ in the sum by vₐ − μ changes nothing because Σₐ pₐ(vₐ − μ) = μ − μ = 0. What remains is a sum of squares with a nonpositive coefficient.",
            "Дифференцируем градиент b − M r и берём скалярное произведение с v. Вторая производная равна −max(M, 0) Σₐ pₐ vₐ(vₐ − μ). В сумме можно заменить первый множитель vₐ на vₐ − μ, ведь Σₐ pₐ(vₐ − μ) = μ − μ = 0. Осталась сумма квадратов с неположительным коэффициентом."),
        ],
        equation: "vᵀ H v = −max(M, 0) Σₐ pₐ (vₐ − μ)² ≤ 0",
        closingParagraphs: [
          words(
            "Here H is the matrix of second derivatives at one prefix. To read off column j, move only logit j by setting vⱼ = 1 and all other components to zero. Then μ = pⱼ. Entry (a, j) is pₐ(vₐ − pⱼ) multiplied by −M for the ordinary score, by zero for full centering and by −max(M, 0) for v2. Lean checks each entry directly.",
            "Здесь H — матрица вторых производных на одном префиксе. Чтобы получить столбец j, сдвинем только логит j. Положим vⱼ = 1 и обнулим остальные компоненты. Тогда μ = pⱼ. Для элемента (a, j) умножаем pₐ(vₐ − pⱼ) на −M у обычного скора, на ноль при полном центрировании и на −max(M, 0) у v2. В Lean проверены все три формулы."),
          words(
            "For v2 the slope along any straight line can only stay fixed or decrease. This gives concavity, and adding objectives over independent logit vectors preserves the inequality. Lean also proves concavity directly. For M ≥ 0 the gap below any tangent is M times a nonnegative KL divergence. For M < 0 the selected objective is linear.",
            "У v2 вдоль любой прямой наклон постоянен или убывает. Это и даёт вогнутость. При сложении целей по независимым векторам логитов неравенство сохраняется. В Lean есть и прямое доказательство. При M ≥ 0 расстояние по вертикали от касательной до графика равно M, умноженному на неотрицательное расхождение KL. При M < 0 выбранная цель линейна."),
          words(
            "There is still room to go wrong. The root objective z/3 grows without bound. And moving a network weight can trace a curved path through logits. If a scalar weight w produced z = w², even that straight root objective would become w²/3 with second derivative +2/3. Any claim about stable training needs a separate test.",
            "Что всё ещё может пойти не так? Цель в корне z/3 не ограничена сверху. А при движении веса сети логиты могут идти по кривой. Если бы скалярный вес w давал z = w², даже линейная цель в корне превратилась бы в w²/3 со второй производной +2/3. Устойчивость обучения нужно проверять отдельно."),
        ],
        sources: [
          { label: words("Lean · replay_change, ordinary_gap and selective_concave", "Lean · тождество replay_change, зазор и вогнутость selective_concave"), href: objective },
          { label: words("Lean · first_push, hessian_entry and hessian_variance", "Lean · первый градиент, hessian_entry и hessian_variance"), href: curvature },
        ],
      },
      {
        title: words("Does it help a decoder?", "Помогает ли это декодеру?"),
        paragraphs: [
          words(
            "Give one transformer four prompts. Pay one for exactly matching 1010, 0101, 1100 or 0011 respectively. The single-block decoder has 600 trainable parameters, including its positional embeddings. We used the same RLOO rule throughout, with no critic, return estimate or division by a sample standard deviation. Only the choice of score varied.",
            "Дадим одному трансформеру четыре запроса. За точное совпадение с 1010, 0101, 1100 и 0011 соответственно платим единицу. У декодера один блок и 600 обучаемых параметров, включая позиционные векторы. Во всех вариантах использовали один и тот же RLOO без критика, оценки будущих наград и деления на стандартное отклонение. Меняли только выбор скора."),
          words(
            "Each of 64 rounds drew eight answers per prompt. We took eight gradient steps of size 1/8 on those groups, averaging over all four prompts. We paired starting weights and random number streams across methods on 2,048 fresh seeds, 11000–13047. Once policies diverge, the same random numbers can give different answers.",
            "В каждом из 64 раундов генерировали восемь ответов на запрос. На этих группах делали восемь шагов градиентного подъёма размера 1/8, усредняя градиент по четырём запросам. Для каждого из 2 048 новых начальных значений генератора от 11000 до 13047 методы получили одинаковые начальные веса и поток случайных чисел. Когда политики расходятся, одни и те же числа могут дать разные ответы."),
          words(
            "For each prompt we multiplied the four conditional probabilities along its correct path. The middle column averages these exact probabilities over training prompts and runs. The last counts runs in which even the weakest prompt reached 1/2.",
            "Для каждого запроса перемножили четыре условные вероятности вдоль правильного пути. В среднем столбце эти точные вероятности усреднены по обучающим запросам и запускам. Справа посчитаны запуски, в которых даже худший запрос достиг 1/2."),
        ],
        table: {
          caption: words("Final probability of the correct answer with RLOO", "Итоговая вероятность верного ответа с RLOO"),
          headings: [words("Center when", "Когда центрировать"), words("Mean", "Среднее"), words("All four ≥ 1/2", "Все четыре ≥ 1/2")],
          rows: [
            [words("Never", "Никогда"), words("45.11%", "45,11%"), "22 / 2048"],
            [words("Always", "Всегда"), words("46.43%", "46,43%"), "28 / 2048"],
            ["M < 0 · Capri-RL v2", words("51.32%", "51,32%"), "43 / 2048"],
            ["M > 0", words("38.88%", "38,88%"), "5 / 2048"],
          ],
        },
        closingParagraphs: [
          words(
            "Subtract full centering from v2 within each seed. The mean gain was 4.89 percentage points, with a paired standard error of 0.53 points (sample standard deviation of the differences divided by √2048). The opposite sign gave the lowest mean. This comparison isolates the score choice under RLOO. It says little about unseen prompts or a version trained with a critic.",
            "Для каждого начального значения вычтем результат полного центрирования из результата v2. Средняя разность составила 4,89 процентного пункта, парная стандартная ошибка — 0,53 пункта. Для неё выборочное стандартное отклонение разностей разделили на √2048. Противоположный выбор знака дал худшее среднее. Это сравнение выделяет влияние скора при RLOO. Перенос на новые запросы и сравнение с критиком остаются открытыми вопросами."),
        ],
        sources: [
          { label: words("Decoder, runs and replication commands · v2 is called Negative in the tables", "Декодер, запуски и команды воспроизведения · в таблицах v2 обозначен Negative"), href: decoder },
        ],
      },
      {
        title: words("What if all eight miss?", "Что, если ошиблись все восемь?"),
        paragraphs: [
          words(
            "Imagine eight copies of 00. Each reward equals its neighbours’ mean. Now every Aᵢ is zero, so every column b(a) is zero on every branch. This also happens if all answers win. No amount of replay of this group can supply a reward gradient.",
            "Представьте восемь копий 00. Каждая награда равна среднему остальных. Теперь все Aᵢ равны нулю, значит, и каждый столбец b(a) на каждой ветви нулевой. То же происходит, если выиграли все. Сколько ни повторяй такую группу, градиента от награды не появится."),
          words(
            "We tried a separate exploration rule. After eight failures, on each pass pick one failed answer uniformly and add 0.3(1/2 − p) to the logit gradient on its path. This nudges each conditional bit toward a fair coin. It is an extra update outside v2. The KL term derived above has coefficient zero here.",
            "Мы испытали отдельное правило для исследования других ответов. После восьми неудач на каждом проходе равновероятно выбираем один из этих ответов и вдоль его пути добавляем к градиенту логита 0,3(1/2 − p). Это сдвигает условные вероятности к честной монете. Такое обновление выходит за рамки v2. У выведенного выше штрафа KL здесь нулевой коэффициент."),
          words(
            "Keep the output at eight bits and repeat each four-bit target twice. Change only how many leading bits must match. The same schedule on 1,024 new seeds (35000–36023) gave these exact success probabilities averaged over prompts and runs.",
            "Зафиксируем длину ответа в восемь битов и повторим каждую четырёхбитную цель дважды. Меняем только число первых битов, которые должны совпасть. При том же расписании на 1 024 новых начальных значениях (35000–36023) получили такие точные вероятности успеха в среднем по запросам и запускам."),
        ],
        table: {
          caption: words("Eight bits generated in every condition", "Во всех случаях сгенерировано восемь битов"),
          headings: [words("Bits checked", "Проверено битов"), "Capri-RL v2", words("With exploration", "С добавкой")],
          rows: [
            ["4", words("45.77%", "45,77%"), words("64.44%", "64,44%")],
            ["6", words("34.09%", "34,09%"), words("2.58%", "2,58%")],
            ["8", words("6.76%", "6,76%"), words("0.41%", "0,41%")],
          ],
        },
        closingParagraphs: [
          words(
            "With six bits checked, getting five right pays exactly as much as getting all six wrong. The fair-coin update can undo a good beginning. Can we tell which fork needs another try when all we see is eight zeros?",
            "Когда проверяют шесть битов, ответ с пятью верными битами получает столько же, сколько ответ с шестью ошибками. Возврат к честной монете может испортить удачное начало. Как понять, в какой именно развилке стоит попробовать ещё раз, если мы видим только восемь нулевых наград?"),
        ],
        sources: [
          { label: words("Fixed-length control and the failed-path update", "Контроль с фиксированной длиной и обновление на неудачном пути"), href: exploration },
        ],
      },
    ],
  };
}

export const selectiveCentering = article(false);
export const selectiveCenteringRussian = article(true);
