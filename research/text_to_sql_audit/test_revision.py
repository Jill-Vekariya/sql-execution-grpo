import unittest, tempfile
from recalculate import *
class TestRevision(unittest.TestCase):
    def setUp(self):self.r=read('criteria.csv')[0]
    def test_human_only(self):
        r=dict(self.r,coverage='full',human='reported',human_blinding='yes',check_independent_of_reward='yes apart from reference')
        self.assertTrue(checked(r,'strict'))
        self.assertFalse(checked(dict(r,human_blinding='U'),'strict'))
    def test_partial(self):
        r=dict(self.r,coverage='common subset',human='reported')
        self.assertTrue(checked(r))
        self.assertFalse(checked(r,'strict'))
    def test_unknown(self):
        for v in ['U','NA','EA','NR']:
            self.assertFalse(checked(dict(self.r,human=v,coverage='full')))
    def test_proxy(self):
        r=dict(self.r,exact='reported',coverage='full')
        self.assertFalse(checked(r))
        self.assertTrue(checked(r,'broad'))
    def test_no_positive(self):self.assertEqual(ratio([dict(self.r,EX_R='1')]),'undefined')
    def test_tie_break(self):
        a=dict(self.r,row_order=1)
        b=dict(self.r,row_order=2)
        self.assertEqual(focal([b,a]),[a])
        self.assertEqual(focal([dict(a,vote=1),b]),[b])
    def test_duplicates(self):
        with self.assertRaises(ValueError):validate([self.r,self.r])
    def test_study_count(self):
        r=read('criteria.csv')[:2]
        self.assertEqual(ever(r),'1/1')
        self.assertEqual(ratio(focal(r)),'0/1')
    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)/'results'
            compile_tables(d)
            for f in (root/'tables').iterdir():
                self.assertEqual(f.read_text(encoding='utf-8'),(d/f.name).read_text(encoding='utf-8'))
if __name__=='__main__':unittest.main()
