import argparse
import json
from pathlib import Path
import pandas as pd
from solution import extract, amount, metric


def main():
    """Анализируем данные, пробуем простые гипотезы"""

    parser = argparse.ArgumentParser()
    parser.add_argument('--data',  # Можно указать свою папку с датасетом
                        type=Path,
                        required=True)
    args = parser.parse_args()

    for df_type in ('train', 'val', 'test'):
        df = pd.read_csv(args.data / f'{df_type}.csv',
                         dtype=str,   # Оставляет значения по умолчанию, без преобразований
                         keep_default_na=False)

        print(f'\n{df_type}: {len(df)} строк')
        print(df.vertical.value_counts())

        if 'target' not in df:
            continue

        print(pd.crosstab(df.vertical, df.target != 'NONE'))  # False цены нет, True цена есть

        found = 0
        exact = 0
        positive = 0
        last, maximum = [], []
        """Здесь строим два baseline, первый - То что последняя названная цена будет итоговым предложением;
        второй - Ищем просто максимальную сумму
        """
        for row in df.itertuples(index=False):
            texts = [m['text'] for m in json.loads(row.payload) if not m['side'] and m.get('text')] # Извлекаем сообщения покупателя
            spans = [s[a:b] for s in texts for a,b in extract(s)]  # Получаем посимвольные границы возможных цен

            last.append(spans[-1] if spans else 'NONE')
            maximum.append(max(spans, key=amount) if spans else 'NONE')

            if row.target != 'NONE':
                positive += 1
                exact += any(row.target in s for s in texts) # Проверяем можно ли вообще извлечь правильный ответ из сообщения покупателя
                found += row.target in spans # Проверяем нашла ли функция нужный фрагмент

        print('Можно извлечь правильный ответ из сообщения:', exact, '/', positive)
        print('Recall:', found, '/', positive)
        print()
        if df_type == 'val':
            print('Последняя цена:', metric(df, last))
            print('Максимальная цена:', metric(df, maximum))


if __name__ == '__main__':
    main()
