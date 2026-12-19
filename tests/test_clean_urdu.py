import unittest

import numpy as np

from bilingual.data.clean_urdu import (
    NearDuplicateIndex,
    clean_document,
    exact_key,
    minhash,
    passes_quality,
    remove_noise,
    strip_markup,
)

URDU_PARAGRAPH = (
    "پاکستان جنوبی ایشیا کا ایک ملک ہے جس کی آبادی پچیس کروڑ سے زیادہ ہے۔ "
    "اس کا دارالحکومت اسلام آباد ہے اور سب سے بڑا شہر کراچی ہے جو ایک اہم بندرگاہ بھی ہے۔ "
    "ملک کی قومی زبان اردو ہے جبکہ انگریزی دفتری زبان کے طور پر استعمال ہوتی ہے۔"
)


class TestStripMarkup(unittest.TestCase):
    def test_html_tags_are_removed(self):
        self.assertNotIn("<", strip_markup('<p class="x">اردو</p><br/>'))

    def test_entities_are_decoded(self):
        self.assertIn("&", strip_markup("اردو &amp; انگریزی"))
        self.assertNotIn("&amp;", strip_markup("اردو &amp; انگریزی"))

    def test_urls_and_emails_are_removed(self):
        text = strip_markup("دیکھیں https://example.com/page?x=1 یا لکھیں info@example.org پر")
        self.assertNotIn("example", text)

    def test_comparison_sign_in_text_is_kept(self):
        self.assertIn("<", strip_markup("قیمت 5 < 10 ہے"))


class TestRemoveNoise(unittest.TestCase):
    def test_replacement_and_control_characters_are_removed(self):
        self.assertEqual(remove_noise("ار�دو\x07"), "اردو")

    def test_lone_surrogate_is_removed(self):
        self.assertEqual(remove_noise("اردو\ud800"), "اردو")

    def test_emoji_is_removed(self):
        self.assertEqual(remove_noise("زبردست😀"), "زبردست")

    def test_long_punctuation_runs_are_shortened(self):
        self.assertEqual(remove_noise("واہ!!!!!!!"), "واہ!!!")

    def test_newlines_survive(self):
        self.assertEqual(remove_noise("ایک\nدو"), "ایک\nدو")


class TestCleanDocument(unittest.TestCase):
    def test_symbol_heavy_lines_are_dropped(self):
        text = clean_document(URDU_PARAGRAPH + "\n| 12 | 34 | 56 | -- | ++ |")
        self.assertEqual(text, URDU_PARAGRAPH)

    def test_arabic_letters_are_normalized(self):
        self.assertIn("ی", clean_document("علي"))

    def test_quality_rejects_short_or_english_documents(self):
        self.assertTrue(passes_quality(URDU_PARAGRAPH))
        self.assertFalse(passes_quality("بہت مختصر"))
        self.assertFalse(passes_quality("This is an English paragraph. " * 20))


class TestDeduplication(unittest.TestCase):
    def test_exact_key_ignores_punctuation_and_spacing(self):
        self.assertEqual(exact_key("اردو،  زبان۔"), exact_key("اردو زبان"))

    def test_near_duplicate_is_detected(self):
        index = NearDuplicateIndex()
        index.add(minhash(URDU_PARAGRAPH * 3))
        self.assertTrue(index.is_duplicate(minhash(URDU_PARAGRAPH * 3 + " مزید ایک جملہ۔")))

    def test_different_document_is_not_duplicate(self):
        index = NearDuplicateIndex()
        index.add(minhash(URDU_PARAGRAPH))
        other = "کرکٹ پاکستان کا مقبول ترین کھیل ہے اور ملک نے انیس سو بانوے میں عالمی کپ جیتا تھا جس کے کپتان عمران خان تھے۔"
        self.assertFalse(index.is_duplicate(minhash(other)))

    def test_minhash_is_deterministic(self):
        self.assertTrue(np.array_equal(minhash(URDU_PARAGRAPH), minhash(URDU_PARAGRAPH)))


if __name__ == "__main__":
    unittest.main()
