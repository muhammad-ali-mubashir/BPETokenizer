import os
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from bilingual.config import BASE_MODEL, SYSTEM_PROMPT
from bilingual.evaluation.sft_loss import completion_tokens


class CompletionTokensTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from transformers import AutoTokenizer

            cls.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        except OSError:
            raise unittest.SkipTest("base model tokenizer not in the local cache")

    def test_prompt_is_a_prefix_and_reply_follows(self):
        row = {
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "پاکستان کا دارالحکومت کیا ہے؟"}],
            "completion": [{"role": "assistant", "content": "اسلام آباد۔"}],
        }
        full, start = completion_tokens(self.tokenizer, row)
        prompt_only = self.tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=True)["input_ids"]
        self.assertEqual(full[:start], prompt_only)
        self.assertTrue(self.tokenizer.decode(full[start:]).startswith("اسلام آباد۔<|im_end|>"))


if __name__ == "__main__":
    unittest.main()
