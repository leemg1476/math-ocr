"""Local, reproducible verification. No external OCR needed."""
from pathlib import Path
import unittest, hashlib, json
from evaluate import exact,expr,metric,ROOT

class Metrics(unittest.TestCase):
    def test_value_groups(self):
        for a,b in [('5.3 ± 1.5',['5.3 ± 1.5']),('2,150±2.8',['2,150±2.8']),
                    ('5.7 ±1.1',['5.7','±1.1']),('12:30:41.8 -0.90 +.75',['12:30:41.8','-0.90','+.75'])]:
            self.assertEqual(expr.findall(a),b)
    def test_strict(self):
        for a,b in [('1,001','1.001'),('1,001','1001'),('±1.5','+1.5'),('5.3 ± 1.5','5.3±1.5'),
                    ('-.25','.25'),('+.45','+45'),('11','113'),('1.00','1.0'),('125.00%','125.00')]:
            self.assertEqual(exact(a,b)['fields_match'],0)
            self.assertEqual(exact(a,a)['fields_match'],1)
    def test_extra(self):
        r=exact('2 2','2 2 2')
        self.assertEqual((r['fields_ref'],r['fields_match'],r['fields_out']),(2,2,3))
    def test_space(self):
        self.assertEqual(metric('1 2\n3','12 3')['err'],2)
        self.assertEqual(metric('1 2\n3','12 3')['plain_err'],0)
    def test_code(self):
        for n,h in json.loads((ROOT/'v8/frozen.json').read_text()).items():
            self.assertEqual(hashlib.sha256((ROOT/n).read_bytes()).hexdigest(),h,n)
if __name__=='__main__':unittest.main()

