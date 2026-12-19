import unittest

import numpy as np

from bilingual.data.build_cpt import BLOCK, build_mix

URDU_TOKEN, ENGLISH_TOKEN = 1, 2


def stream(token, blocks):
    return np.full(blocks * BLOCK, token, np.uint32)


class TestBuildMix(unittest.TestCase):
    def test_share_and_budget_are_respected(self):
        mix = build_mix(stream(URDU_TOKEN, 20), stream(ENGLISH_TOKEN, 20), 10 * BLOCK, 0.7)
        self.assertEqual(mix.shape, (10, BLOCK))
        self.assertEqual(int((mix[:, 0] == URDU_TOKEN).sum()), 7)

    def test_pure_urdu_mix_has_no_english(self):
        mix = build_mix(stream(URDU_TOKEN, 10), stream(ENGLISH_TOKEN, 10), 10 * BLOCK, 1.0)
        self.assertTrue((mix == URDU_TOKEN).all())

    def test_mixes_share_a_common_urdu_prefix(self):
        urdu = np.arange(30 * BLOCK, dtype=np.uint32)
        english = np.full(30 * BLOCK, 10**9, np.uint32)
        small = build_mix(urdu, english, 10 * BLOCK, 0.5)
        large = build_mix(urdu, english, 10 * BLOCK, 0.9)
        small_urdu = {row[0] for row in small if row[0] != 10**9}
        large_urdu = {row[0] for row in large if row[0] != 10**9}
        self.assertTrue(small_urdu < large_urdu)

    def test_too_small_stream_raises(self):
        with self.assertRaises(ValueError):
            build_mix(stream(URDU_TOKEN, 2), stream(ENGLISH_TOKEN, 2), 10 * BLOCK, 0.5)

    def test_mix_is_shuffled_deterministically(self):
        args = (stream(URDU_TOKEN, 20), stream(ENGLISH_TOKEN, 20), 10 * BLOCK, 0.5)
        self.assertTrue(np.array_equal(build_mix(*args), build_mix(*args)))
        self.assertFalse((build_mix(*args)[:5, 0] == URDU_TOKEN).all() and (build_mix(*args)[5:, 0] == ENGLISH_TOKEN).all())


if __name__ == "__main__":
    unittest.main()
