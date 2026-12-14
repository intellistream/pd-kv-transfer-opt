import unittest
from fair_admission import FairAdmission, Session


class AdmissionTests(unittest.TestCase):
    def test_limits_and_oldest_ready(self):
        states = [Session(f'{p}-{i}', str(p), i) for p in range(4) for i in range(10)]
        gate = FairAdmission(states)
        first = gate.admit(20)
        self.assertEqual(len(first), 12)
        self.assertTrue(all(sum(s.pair == str(p) for s in first) == 3 for p in range(4)))
        self.assertTrue(all(s.ready_at <= 2 for s in first))
        gate.finish('0-0', 21)
        self.assertEqual([s.identity for s in gate.admit(20)], ['0-3'])

    def test_no_early_send_or_same_session_overlap(self):
        gate = FairAdmission([Session('one', 'pair0', 4)])
        self.assertEqual(gate.admit(3), [])
        self.assertEqual(len(gate.admit(4)), 1)
        self.assertEqual(gate.admit(5), [])
        gate.finish('one', 9)
        self.assertEqual(gate.admit(8), [])
        self.assertEqual(len(gate.admit(9)), 1)


if __name__ == '__main__':
    unittest.main()
