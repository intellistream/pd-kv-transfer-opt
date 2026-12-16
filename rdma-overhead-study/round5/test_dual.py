from dual_load import select
from unittest import TestCase

class Allocation(TestCase):
    def test_split(self):
        for n in range(20):
            candidates = list(range(0,n,2))
            for arm in "ABC":
                for ratio in (0,.22,.5,1):
                    x,y = select(n,candidates,arm,ratio)
                    assert set(x)<=set(candidates)
                    assert sorted(x+y)==list(range(n))
                    assert len(x)==dict(A=0,B=len(candidates),C=min(len(candidates),int(n*ratio+.5)))[arm]

    def test_invalid(self):
        with self.assertRaises(ValueError):
            select(2,[2],"B",0)
