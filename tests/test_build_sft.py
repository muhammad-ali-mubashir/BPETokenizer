import unittest

from bilingual.config import SYSTEM_PROMPT
from bilingual.data.build_sft import (
    as_chat,
    balanced_by_category,
    contamination_index,
    example,
    expected_language,
    is_contaminated,
    passes_quality,
)


class TestExpectedLanguage(unittest.TestCase):
    def test_urdu_prompt_expects_urdu(self):
        self.assertEqual(expected_language("صحت مند رہنے کے طریقے بتائیں"), "ur")

    def test_english_prompt_expects_english(self):
        self.assertEqual(expected_language("Give me three tips for sleeping better."), "en")

    def test_translation_requests_follow_the_target_language(self):
        self.assertEqual(expected_language("Translate into Urdu: I love books."), "ur")
        self.assertEqual(expected_language("اس جملے کا انگریزی میں ترجمہ کریں: میں کتابیں پسند کرتا ہوں"), "en")


class TestQuality(unittest.TestCase):
    def test_good_urdu_pair_passes(self):
        self.assertTrue(passes_quality(example("پاکستان کی قومی زبان کیا ہے؟", "پاکستان کی قومی زبان اردو ہے۔", "t", "qa")))

    def test_reply_in_wrong_language_fails(self):
        self.assertFalse(passes_quality(example("پاکستان کی قومی زبان کیا ہے؟", "The national language of Pakistan is Urdu.", "t", "qa")))

    def test_pashto_text_fails(self):
        self.assertFalse(passes_quality(example("څلور ملګري په یوه قطار کې ناست دي", "ښه", "t", "qa")))

    def test_empty_prompt_fails(self):
        self.assertFalse(passes_quality(example("", "جواب", "t", "qa")))


class TestDecontamination(unittest.TestCase):
    def test_eval_prompt_is_flagged(self):
        grams = contamination_index()
        item = example("If a train travels 60 km in one hour, how far will it travel in three hours at the same speed?", "180 km", "t", "qa")
        self.assertTrue(is_contaminated(item, grams))

    def test_unrelated_prompt_is_not_flagged(self):
        grams = contamination_index()
        item = example("Write a haiku about autumn leaves falling in a quiet garden.", "Leaves drift slowly down", "t", "qa")
        self.assertFalse(is_contaminated(item, grams))


class TestFormatting(unittest.TestCase):
    def test_chat_format_has_system_user_and_assistant(self):
        chat = as_chat(example("Hello?", "Hi there.", "t", "qa"))
        self.assertEqual([m["role"] for m in chat["prompt"]], ["system", "user"])
        self.assertEqual(chat["prompt"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(chat["completion"], [{"role": "assistant", "content": "Hi there."}])

    def test_balancing_takes_from_every_category(self):
        items = [{"category": "a"}] * 100 + [{"category": "b"}] * 5
        chosen = balanced_by_category(items, 20, __import__("random").Random(0))
        self.assertEqual(len(chosen), 20)
        self.assertEqual(sum(item["category"] == "b" for item in chosen), 5)


if __name__ == "__main__":
    unittest.main()
