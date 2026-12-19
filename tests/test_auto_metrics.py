import unittest

from bilingual.evaluation.auto_metrics import is_code_switched, is_repetitive, reply_language, score


def row(task, language, response, reference="ref"):
    return {"task": task, "language": language, "response": response, "reference": reference}


class TestLanguage(unittest.TestCase):
    def test_reply_language(self):
        self.assertEqual(reply_language("یہ اردو ہے"), "ur")
        self.assertEqual(reply_language("This is English"), "en")

    def test_urdu_with_one_english_word_is_not_code_switched(self):
        self.assertFalse(is_code_switched("میں نے آج اپنے دفتر میں کمپیوٹر پر بہت سارا کام کیا اور Google استعمال کیا"))

    def test_half_and_half_is_code_switched(self):
        self.assertTrue(is_code_switched("پاکستان is a country in South Asia جس کا دارالحکومت"))


class TestRepetition(unittest.TestCase):
    def test_loop_is_detected(self):
        self.assertTrue(is_repetitive("the cat sat on the mat " * 10))

    def test_normal_text_is_not_repetitive(self):
        self.assertFalse(is_repetitive("Regular exercise strengthens the heart, helps control weight and improves mood for most people."))


class TestScore(unittest.TestCase):
    def test_consistency_and_chrf(self):
        rows = [
            row("qa", "ur", "اسلام آباد"),
            row("qa", "en", "اسلام آباد"),
            row("translation", "en", "The children are playing cricket.", "The children are playing cricket."),
        ]
        summary = score(rows)
        self.assertAlmostEqual(summary["all"]["language_consistency"], 2 / 3, places=3)
        self.assertEqual(summary["translation"]["chrf"], 100.0)
        self.assertEqual(summary["reply_ur"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
