"""Run beside app.py: python -m unittest test_engine -v"""
import random
import unittest
import app as m

class TestGameAI(unittest.TestCase):
    def test_win_and_legal_input(self):
        b,p,h=m.parse_position("A1 B1 A2 C1")
        self.assertEqual(m.outcome(m.play(b,6,p))[0],"X")
        with self.assertRaises(ValueError): m.parse_position("A1 A1")
        with self.assertRaises(ValueError): m.parse_position("A1 B1 A2 C1 A3 C3")

    def test_symmetry(self):
        self.assertEqual(len(set(m.TRANSFORMS)),8)
        b,p,_=m.parse_position("A1 B2 C3")
        for transform in m.TRANSFORMS:
            self.assertEqual(m.canonical(b),m.canonical(tuple(b[i] for i in transform)))

    def test_exact_agreement(self):
        rng=random.Random(31)
        for _ in range(35):
            b,p=m.BLANK,"X"
            for _ in range(rng.randint(2,7)):
                if m.outcome(b)[0]:break
                b=m.play(b,rng.choice(m.legal_moves(b)),p);p=m.opponent(p)
            if m.outcome(b)[0]:continue
            results=[m.analyze(b,p,a,ordering=rng.choice(m.ORDERINGS)) for a in m.EXACT]
            expected={c.move:c.score for c in results[0].candidates}
            for result in results:
                self.assertEqual({c.move:c.score for c in result.candidates},expected)
                for candidate in result.candidates:
                    board,turn=b,p
                    for move in candidate.variation:
                        board=m.play(board,move,turn);turn=m.opponent(turn)
                    self.assertEqual(m.terminal_value(board,p,len(candidate.variation)),candidate.score)

    def test_mcts_accounting(self):
        b,p,_=m.parse_position("A1 B1 A2 C1")
        report=m.analyze(b,p,m.MCTS,budget=1000,rng=random.Random(42))
        self.assertEqual(report.chosen,6)
        self.assertEqual(sum(c.visits for c in report.candidates),1000)
        for c in report.candidates:
            self.assertEqual(c.visits,c.wins+c.draws+c.losses)

    def test_q_learning_reproducible(self):
        q,curve=m.train_q(500,42)
        q2,curve2=m.train_q(500,42)
        self.assertTrue(q)
        self.assertEqual(q,q2)
        self.assertEqual(curve,curve2)
        self.assertTrue(all(-1<=v<=1 for v in q.values()))

    def test_paired_arena(self):
        totals,rows=m.run_arena(m.SYM,m.MCTS,4,2,200,42,{})
        self.assertEqual(sum(totals.values()),4)
        for pair in (0,2):
            self.assertEqual(rows[pair]["Moves"].split()[:2],rows[pair+1]["Moves"].split()[:2])
        for row in rows:
            b,p,h=m.parse_position(row["Moves"])
            self.assertEqual(m.outcome(b)[0],row["Result"])

if __name__=="__main__": unittest.main()
