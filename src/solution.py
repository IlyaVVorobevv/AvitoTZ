import argparse, json, re
from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack


V = ['Goods', 'Transport', 'Realty', 'Services']
NUM = re.compile(r'\d+(?:(?:[ \u00a0\u202f.,]\d{3})(?!\d))*(?:[.,]\d+)?')
WRITTEN_NUM = re.compile(r"\d+(?:(?:['’ \u00a0\u202f.,]\d{3})(?!\d))*(?:[.,]\d+)?")
APOSTROPHE_GROUPS = re.compile(r"\d{1,3}(?:['’]\d{3})+")
COLLOQUIAL_UNIT = re.compile(r'\s*(?:милл?\.?|миль\.?|млрд\.?|тысч\.?|ты[шщ]\.?|тиш\.?|м\s*р\.?)(?![а-яa-z])', re.I)
EXTRA_CURRENCY = re.compile(r'\s*(?:[₽$€]|р[эе]|дирхам(?:а|ов)?|тенге|сом(?:а|ов)?)(?![а-яa-z])', re.I)
PREFIX_AMOUNT = re.compile(
    r'(?<![а-яa-z\d])(?:миллион(?:а|ов)?|лям(?:а|ов)?|милл?\.?|тысяч(?:а|и|у|ей)?|'
    r'тыщ(?:а|и|у)?|тыс\.?|млн\.)\s+\d{1,3}(?![\d.,])', re.I
)
COMPOUND_AMOUNT = re.compile(r'(?:млн\.?|милл?\.?|лям|миль\.?|[mм]\.?)\s+\d{1,3}(?![\d.,])', re.I)
WRITTEN_RATE = re.compile(r'\s+(?:в|за)\s+(?:месяц|мес\.?|сутки|час|день|квадрат|квадратный метр|занятие|урок)(?![а-яa-z])', re.I)
CURRENCY_SYMBOLS = frozenset('₽$€')

# Обозначения тысяч и миллионов
UNIT = re.compile(
    r'\s*(?:'
    r'миллион(?:а|ов)?|мильон|милион|млн\.?|'
    r'лям(?:а|ов)?|кк|kk|'
    r'тысяч(?:а|и|у|ей)?|тыщ(?:а|и|у)?|тыс\.?|'
    r'т\s*\.?\s*р\.?|тр\.?|'
    r'[ткkmм]\.?(?![а-яa-z])|мл\.?'
    r')(?![а-яa-z])',
    re.I
)

# Обозначения валют
CUR = re.compile(
    r'\s*(?:'
    r'рублей|рубля|рубль|руб\.?|р\.?(?![а-я])|'
    r'₽|\$|€|'
    r'доллар(?:ов|а)?|usd|eur|у\.?е\.?'
    r')(?![а-яa-z])',
    re.I
)

# Единицы тарифов
PER = re.compile(
    r'\s*/\s*(?:'
    r'месяц|мес\.?|сутки|час|день|шт\.?|м2|м²'
    r')',
    re.I
)

# Разговорные обозначения сумм
WORD = re.compile(
    r'(?<![а-яё])(?:'
    r'один|одна|одну|два|две|три|четыре|'
    r'пять|шесть|семь|восемь|девять|'

    r'десять|\w{3,8}надцать|'
    r'двадцать|тридцать|сорок|пятьдесят|'
    r'шестьдесят|семьдесят|восемьдесят|девяносто|'

    r'сто|двести|триста|четыреста|пятьсот|'
    r'шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|'
    r'полтора|полторы|'
    r'миллион(?:а|ов)?|мильон|милион|'
    r'полмиллиона|лям(?:а|ов|он)?|лимон|'
    r'тысяч(?:а|у|и)?|тыщу|тыща|тыс|'
    r'сотк[ауи]|полтинник|десятк[ау]|'
    r'пят[её]рк[ау]|единичку|пару|'
    r'двестиписят|пол цены'
    r')(?![а-яё])',
    re.I
)

# Контекстные признаки: порядок важен для CatBoost
KEY = [
    re.compile(x, re.I)
    for x in [
        # Намерение купить
        r'забер|забрат',
        r'купл|купит',
        r'отда',
        r'возьм|взять',
        r'готов|соглас',
        r'предлаг|предлож',

        r'бюджет|располага',
        r'максим|предел|потолок',
        r'устро|подойдет|подойдёт',

        r'торг|уступ',
        r'цен[ауые]|стоим|стоит',
        r'дорог|дешев',
        r'скид|скин|сниж',
        r'достав|пересыл',
        r'доплат|обмен',

        r'пробег|км|километр',
        r'год|года|г\.в',
        r'размер|длин|ширин|высот',
        r'метр|м²|квадрат|площад',
        r'час|минут|день|дней|сутки',
        r'штук|шт\b|колич',

        r'адрес|улиц|дом\b|квартир',
        r'телефон|номер',

        r'сдела|можно|можете',
        r'есть|имеется|имею',
        r'только|всего',
        r'руб|₽|тыс|млн',
        r'за\s*$',
        r'до\s*$',
        r'от\s*$',
        r'по\s*$',
        r'на\s*$',
        r'не\s*$',
        r'больше|выше',
        r'меньше|ниже',
        r'месяц|аренд',
        r'сколько|какая',
    ]
]

def extract(s):
    """Находим возможные цены и возвращаем их посимвольные границы"""
    out = set()

    def add(a, b):
        def put(e):
            out.add((a, e))
            if s[e - 1] == '.':
                out.add((a, e - 1))
        put(b)
        ends = [b]
        u = UNIT.match(s, b)
        if u:
            put(u.end())
            ends.append(u.end())
        for e in ends[:]:
            c = CUR.match(s, e)
            if c:
                put(c.end())
                ends.append(c.end())
        for e in ends:
            p = PER.match(s, e)
            if p:
                put(p.end())
        if u and re.search(r'млн|миллион|лям', u.group(), re.I):
            t = re.match(r'\s+\d{1,3}(?!\d)', s[u.end():])
            if t:
                e = u.end() + t.end()
                put(e)
                for pat in [UNIT, CUR]:
                    m = pat.match(s, e)
                    if m:
                        put(m.end())
    for m in NUM.finditer(s):
        a, b = m.span()
        add(a, b)
        for p in re.finditer(r'\d+', m.group()):
            if p.start() and m.group()[p.start() - 1].isspace():
                add(a + p.start(), b)
        if a and s[a - 1] in '$€₽':
            out.add((a - 1, b))

    w = list(WORD.finditer(s))
    for i, m in enumerate(w):
        add(*m.span())
        for j in range(i + 1, min(i + 5, len(w))):
            if not s[w[j - 1].end():w[j].start()].isspace():
                break
            add(m.start(), w[j].end())
    for number in WRITTEN_NUM.finditer(s):
        start, end = number.span()
        if APOSTROPHE_GROUPS.fullmatch(number.group()):
            out.add((start, end))
            if start and s[start - 1] in CURRENCY_SYMBOLS:
                out.add((start - 1, end))
        if end < len(s) and s[end] in CURRENCY_SYMBOLS:
            out.add((start, end + 1))
        extra = COLLOQUIAL_UNIT.match(s, end) or EXTRA_CURRENCY.match(s, end)
        if extra:
            out.add((start, extra.end()))
            currency = CUR.match(s, extra.end())
            if currency:
                out.add((start, currency.end()))
        compound = COMPOUND_AMOUNT.match(s, end)
        if compound:
            out.add((start, compound.end()))
            suffix = UNIT.match(s, compound.end()) or CUR.match(s, compound.end())
            if suffix:
                out.add((start, suffix.end()))

    out.update(match.span() for match in PREFIX_AMOUNT.finditer(s))
    for start, end in tuple(out):
        rate = WRITTEN_RATE.match(s, end)
        if rate and any(char.isdigit() for char in s[start:end]):
            out.add((start, rate.end()))
    return sorted(out)

def norm(s):
    """Нормализация текста, регистра, удаления цен"""
    return re.sub(r'\d+', '0', s.lower().replace('ё', 'е'))

def amount(s):
    """Примерное преобразование цены из сообщения в число"""
    if PREFIX_AMOUNT.fullmatch(s):
        number = NUM.search(s)
        factor = 1000 if s.lower().startswith('ты') else 1000000
        return float(number.group()) * factor
    if APOSTROPHE_GROUPS.match(s):
        s = s.replace("'", '').replace('’', '')
    m = NUM.search(s)
    if not m:
        return 0.0
    x = re.sub(r'\s', '', m.group())
    x = re.sub(r'[.,]', '', x) if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+', x) else x.replace(',', '.')
    try:
        v = float(x)
    except ValueError:
        return 0.0
    if not np.isfinite(v):
        return 0.0
    t = s[m.end():].strip().lower()
    if re.match(r'млн|миллион|лям|кк|kk|м\b', t):
        v *= 1000000.0
    elif re.match(r'тыс|тыщ|[ткk](?![а-я])|тр', t):
        v *= 1000.0
    return min(v, 1000000000000000.0)  # Ограничиваем слишком большие значения

def candidates(df):
    """Сводим всю задачу к задаче бинарной класификации"""
    rec = []
    X = []
    texts = []
    for rid, row in enumerate(df.itertuples(index=False)):
        msg = json.loads(row.payload)
        ss = [str(m.get('text') or '') for m in msg]
        buy = [not m['side'] for m in msg]
        cc = [(i, a, b) for i, s in enumerate(ss) if buy[i] for a, b in extract(s)]
        vv = [amount(ss[i][a:b]) for i, a, b in cc]
        mx = max(vv, default=0)

        for j, (i, a, b) in enumerate(cc):
            s = ss[i]
            c = s[a:b]
            l = s[:a]
            r = s[b:]
            v = vv[j]

            prev = next((ss[k] for k in range(i - 1, -1, -1) if not buy[k]), '')
            nxt = next((ss[k] for k in range(i + 1, len(ss)) if not buy[k]), '')

            f = [
                # 1. Категория и положение сообщения в диалоге
                V.index(row.vertical),  # Индекс категории
                i,  # Индекс сообщения
                len(ss),  # Всего сообщений
                i / max(1, len(ss) - 1),  # Относительная позиция сообщения

                # 2. Положение кандидата в сообщении
                len(s),  # Длина сообщения
                a,  # Начало кандидата
                b - a,  # Длина кандидата
                len(s) - b,  # Длина текста после кандидата

                # 3. Информация о кандидатах
                len(cc),  # Всего кандидатов
                j,  # Индекс текущего кандидата
                j / max(1, len(cc) - 1),  # Относительная позиция кандидата
                i == cc[-1][0],  # Последнее сообщение с кандидатами?
                sum(buy),  # Количество сообщений покупателя

                # 4. Альтернативные границы кандидата
                sum(k == i for k, _, _ in cc),

                sum(k == i and aa == a
                    for k, aa, _ in cc),

                sum(k == i and bb == b
                    for k, _, bb in cc),

                sum(k == i and aa == a and bb > b
                    for k, aa, bb in cc),

                # 5. Числовые признаки цены
                np.log1p(v),  # Логарифм текущей суммы
                np.log1p(mx),  # Логарифм максимальной суммы
                v == mx,  # Является ли сумма максимальной
                v / max(mx, 1),  # Отношение к максимальной сумме
                sum(z > v for z in vv),  # Количество больших сумм
                sum(z == v for z in vv),  # Количество равных сумм

                # 6. Формат кандидата
                sum(z.isdigit() for z in c),  # Количество цифр
                sum(z.isalpha() for z in c),  # Количество букв
                sum(z.isspace() for z in c),  # Количество пробельных символов

                '.' in c,  # Наличие точки
                ',' in c,  # Наличие запятой
                '?' in s,  # Наличие вопроса в сообщении

                bool(UNIT.search(c)),  # Обозначение разрядности
                bool(CUR.search(c)),  # Обозначение валюты
                bool(re.search(r'[₽$€]', c)),  # Символ валюты
                bool(re.search(r'\d', c)),  # Наличие цифр
                bool(re.search(r'\d$', c)),  # Цифра в конце кандидата
                c.endswith('.'),  # Точка в конце кандидата

                # 7. Диапазоны и границы кандидата
                bool(re.match(r'\s*[-–—]', r)),  # Тире после кандидата
                bool(re.search(r'[-–—]\s*$', l)),  # Тире перед кандидатом

                bool(a and s[a - 1].isalnum()),

                bool(b < len(s) and s[b].isalnum()),

                # 8. Контекст сообщений продавца
                len(prev),  # Длина предыдущего сообщения
                len(nxt),  # Длина следующего сообщения

                bool(re.search(r'\d', prev)),  # Цифры в предыдущем сообщении
                bool(re.search(r'\d', nxt)),  # Цифры в следующем сообщении

                # Количество вхождений кандидата в сообщениях продавца
                sum(
                    ss[k].count(c)
                    for k in range(len(ss))
                    if not buy[k]
                ),
            ]

            for seg in (l[-45:], r[:45], s, prev[-150:], nxt[:150]):
                f.extend((bool(k.search(seg)) for k in KEY))

            X.append(f)

            local = f'VERT_{row.vertical} {norm(l[-130:])} STARTPRICE {norm(c)} ENDPRICE {norm(r[:130])}'
            ctx = f'PREV {norm(prev[-160:])} BUYER {local} NEXT {norm(nxt[:160])}'
            texts.append((local, ctx))
            rec.append((rid, c, int(c == getattr(row, 'target', None))))

    return (pd.DataFrame(rec, columns=['row', 'candidate', 'y']), np.asarray(X, dtype=np.float32), texts)

def metric(df, p):
    """Высчитываем f1 метрику"""
    p = np.asarray(p)
    t = df.target.to_numpy()
    scores = {}
    for v in V:
        m = df.vertical.to_numpy() == v
        a = p[m]
        b = t[m]
        den = (a != 'NONE').sum() + (b != 'NONE').sum()
        scores[v] = float(2 * ((a == b) & (b != 'NONE')).sum() / max(1, den))

    return (float(np.mean(list(scores.values()))), scores)

def top(c, score, n):
    """Находит индекс с макимальной вероятностью"""
    z = c[['row', 'candidate']].copy()
    z['score'] = score
    b = z.loc[z.groupby('row', sort=False).score.idxmax()]
    p = np.full(n, 'NONE', dtype=object)
    q = np.zeros(n)
    p[b.row] = b.candidate
    q[b.row] = b.score
    return (p, q)

def tune(df, p, q):
    """Подбираем оптимальные пороги вероятностей"""
    th = {}
    out = p.copy()
    for v in V:
        m = df.vertical.to_numpy() == v
        t = df.target.to_numpy()[m]
        a = p[m]
        b = q[m]

        def f(x):
            z = np.where(b >= x, a, 'NONE')
            return 2 * ((z == t) & (t != 'NONE')).sum() / max(1, (z != 'NONE').sum() + (t != 'NONE').sum())
        th[v] = float(max(np.linspace(0.05, 0.95, 91), key=f))
        out[m & (q < th[v])] = 'NONE'
    return (metric(df, out), th, out)

def main():
    """Тренеруем на train.csv, выбираем на val.csv, и предсказываем на test.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=Path('answer.csv'))
    ap.add_argument('--threads', type=int, default=6)
    args = ap.parse_args()

    train, val, test = [pd.read_csv(args.data / f'{s}.csv', dtype=str, keep_default_na=False) for s in ('train', 'val', 'test')]
    ds = []
    for n, d in zip(('train', 'val', 'test'), (train, val, test)):
        c, x, t = candidates(d)
        ds.append((c, x, t))
        print(n, len(c), 'candidates', flush=True)
        if 'target' in d:
            print('recall', c[c.y == 1].row.nunique() / int((d.target != 'NONE').sum()), flush=True)

    (ct, xt, tt), (cv, xv, tv), (ce, xe, te) = ds

    model = CatBoostClassifier(iterations=700, depth=7, learning_rate=0.1, thread_count=args.threads, verbose=100, random_seed=42, allow_writing_files=False)
    model.fit(xt, ct.y, eval_set=(xv, cv.y), early_stopping_rounds=80)
    cbv = model.predict_proba(xv)[:, 1]
    cbe = model.predict_proba(xe)[:, 1]
    results = {}
    best = None

    def evaluate(w, sv, se):
        nonlocal best
        p, q = top(cv, sv, len(val))
        met, th, out = tune(val, p, q)
        results[str(w)] = {'macro_f1': met[0], 'per_vertical': met[1], 'thresholds': th}
        print('CatBoost weight', w, met, th, flush=True)

        if best is None or met[0] > best[0]:
            best = (met[0], w, th, out)
            p, q = top(ce, se, len(test))
            final = np.where(q >= test.vertical.map(th).to_numpy(), p, 'NONE')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({'chat_id': test.chat_id, 'target_price': final}).to_csv(args.output, index=False, encoding='utf-8')
            check = pd.read_csv(args.output, dtype=str, keep_default_na=False)
            assert test.chat_id.is_unique and check.chat_id.equals(test.chat_id) and check.target_price.ne('').all()
            print('saved', args.output, flush=True)

        args.output.with_name('metrics.json').write_text(json.dumps({'experiments': results, 'selected_weight': best[1], 'score': metric(val, best[3])}, ensure_ascii=False, indent=2), encoding='utf-8')
    evaluate(1.0, cbv, cbe)

    tr = []
    va = []
    te2 = []
    for idx, an, ng, limit in [(0, 'char', (2, 5), 80000), (1, 'word', (1, 2), 70000)]:
        vec = TfidfVectorizer(analyzer=an, ngram_range=ng, min_df=3, max_features=limit, sublinear_tf=True, dtype=np.float32, token_pattern=r'(?u)\b\w+\b')
        tr.append(vec.fit_transform([t[idx] for t in tt]))
        va.append(vec.transform([t[idx] for t in tv]))
        te2.append(vec.transform([t[idx] for t in te]))

    lr = LogisticRegression(C=8, max_iter=200, solver='liblinear', random_state=42)
    lr.fit(hstack(tr, format='csr'), ct.y)
    lv = lr.predict_proba(hstack(va, format='csr'))[:, 1]
    le = lr.predict_proba(hstack(te2, format='csr'))[:, 1]

    for w in [0.0, 0.25, 0.5, 0.75]:
        evaluate(w, w * cbv + (1 - w) * lv, w * cbe + (1 - w) * le)
    out = best[3]

    print(pd.crosstab(val.vertical, np.select([(val.target == 'NONE') & (out != 'NONE'),
                                               (val.target != 'NONE') & (out == 'NONE'),
                                               (val.target != 'NONE') & (out != 'NONE') & (val.target != out)],
                                              ['false_positive', 'missed', 'wrong_span'], default='correct')), flush=True)


if __name__ == '__main__':
    main()
