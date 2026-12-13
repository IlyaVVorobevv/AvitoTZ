import unittest
import pandas as pd
from src.solution import extract, metric, candidates
import json


class TestSolution(unittest.TestCase):
    def test_exact_spans(self):
        for text, expected in [('За 12,5к заберу', '12,5к'), ('Максимум 13 тысяч', '13 тысяч'),
                               ('Есть 2 500 000 руб.', '2 500 000 руб.'), ('пятьсот тысяч рублей', 'пятьсот тысяч рублей'),
                               ('Готов заплатить 2’450 ₽', '2’450 ₽'), ('Думаю, тысяч 7 уложимся', 'тысяч 7'),
                               ('Могу предложить 45 в месяц', '45 в месяц'), ('Предложу 2мил 400', '2мил 400')]:
            self.assertIn(expected, [text[a:b] for a,b in extract(text)])

    def test_roles(self):
        df = pd.DataFrame([{'vertical':'Goods','target':'12 тысяч','payload':json.dumps([{'side':True,'text':'15 тысяч'},
                                                                                         {'side':False,'text':'За 12 тысяч заберу'}])}])
        rows, _, _ = candidates(df)
        self.assertIn('12 тысяч', rows.candidate.tolist())
        self.assertNotIn('15 тысяч', rows.candidate.tolist())
        self.assertEqual(rows.loc[rows.candidate=='12 тысяч','y'].iloc[0],1)

    def test_metric(self):
        df = pd.DataFrame({'vertical':['Goods']*5+['Transport','Realty','Services'],
                           'target':['13 тысяч','NONE','8.5к','шесть сотен','NONE','5','6','7']})
        score, by = metric(df,['13 тысяч','1 лям','8к','NONE','NONE','5','6','NONE'])
        self.assertAlmostEqual(by['Goods'],1/3)
        self.assertAlmostEqual(score,(1/3+1+1+0)/4)


if __name__=='__main__':
    unittest.main()
