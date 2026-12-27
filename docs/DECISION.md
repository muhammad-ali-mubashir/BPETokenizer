# Decision Log

This file records every design decision in the project: what was decided, why, and which alternatives were rejected. New entries are added as decisions are made.

## Sources

### D1. Use four sources across four genres
- **Decision:** VOA Urdu (news), Urdu Wikipedia (encyclopedia), Urdu Wikisource (literature) and MADLAD-400 Urdu (web).
- **Why:** The PDF requires at least three sources from at least two genres. Four genres give the tokenizer and the Assignment 2 model a broader mix of Urdu.
- **Rejected:**
  - OSCAR: access is gated and currently suspended.
  - CC-100: it has no licence.
  - UFAL Urdu Monolingual Corpus: it is one sentence per line with no document boundaries, which conflicts with splitting by document.

### D2. Scrape VOA Urdu for the self-collected portion
- **Decision:** Scrape `www.urduvoa.com` using its sitemaps, with robots.txt checked for every URL.
- **Why:** VOA content is US public domain, its robots.txt allows article pages, its sitemaps list about 133k articles, and its HTML is simple and server-rendered.
- **Rejected:**
  - BBC Urdu: its robots.txt forbids building datasets.
  - UrduPoint: Cloudflare blocks automated access.
  - Geo: no usable sitemap.
  - Express and ARY: all rights reserved.
- **Note:** VOA articles often cite agencies, for example "according to Reuters". These are VOA's own Urdu write-ups, not reprinted wire copy, so they are kept.

### D3. Drop the Urdu News Dataset 1M
- **Decision:** Don't use it.
- **Why:** The dataset's own preprocessing deleted the letter آ and all punctuation. For example, `اسلام باد` appears instead of `اسلام آباد`, and `خری` instead of `آخری`, and sentences run together without `۔`. The missing letters can't be restored, and training on this text would teach the tokenizer broken words.
- **Replaced by:** Urdu Wikisource, which also adds a literature genre.

### D4. Read Wikimedia text from the CirrusSearch dumps
- **Decision:** Use the `cirrus_search_index` dumps, which include a plain-text `text` field, instead of the XML dumps.
- **Why:** The text is already rendered, so we don't need to write a wiki-markup parser.
- **Rejected:** The XML dump with our own markup stripping. That means more code and more ways to make mistakes.

### D5. Collection targets: VOA 150 MB, MADLAD capped at 700 MB
- **Decision:** Stop VOA at 150 MB, which is three times the 50 MB minimum. Take the first 700 MB of MADLAD. Keep all of Wikipedia and Wikisource.
- **Why:** These sizes bring the corpus to well over 1 GB and stop the noisier web text from dominating it.

### D6. Scrape VOA with four parallel workers
- **Decision:** 4 threads, each waiting 1 second between its own requests, so at most about 4 requests per second.
- **Why:** One request at a time took 2.24 seconds per article, which meant about 15 hours to reach 150 MB. With four workers it takes about 4 hours. robots.txt sets no crawl-delay, and 4 requests per second is a light load for a news site served from a CDN.

## Cleaning

### D7. Drop Wikipedia pages shorter than 500 characters
- **Decision:** Apply a minimum length of 500 characters to Wikipedia only.
- **Why:** 487k of Wikipedia's 730k pages are bot-generated stubs built from templates, for example "X County has an area of … and a population of …". Keeping them would make template phrases dominate the corpus and use up merges on them.
- **Rejected:** One minimum length for every source. It would also delete short ghazals from Wikisource.

### D8. Keep all clean text
- **Decision:** Don't trim the cleaned corpus down to 1 GB.
- **Why:** More data helps the GPT in Assignment 2. BPE training cost depends mostly on the number of unique words, not on raw size.

### D9. Strip Wikisource page headers during extraction
- **Decision:** Remove the `{title} [(year)] by {author} {page_id}{title}[year]{author}` header that starts every Wikisource page. If the page has a subtitle and the author can't be found again, cut everything up to the page ID instead.
- **Why:** It adds the English word "by", page IDs and run-together words to every poem.
- **Note:** The space after "by" is a non-breaking space (U+00A0), so the match uses `\s`.

### D13. Remove Wikimedia rendering failures
- **Decision:** In both wikis, delete Lua error messages (`لوا خطا … ۔`) and the names of templates that failed to render (`سانچہ:…`, for example `سانچہ:PD-India`).
- **Why:** They are error output, not Urdu text. Lua errors appeared in 6,394 Wikisource pages and 241 Wikipedia pages, and template names appeared 5,355 times in Wikisource.

### D14. Keep only main-namespace Wikimedia pages
- **Decision:** Keep namespace 0 (articles and poems) and drop Wikisource's Page (250) and Index (252) namespaces.
- **Why:** Page and Index pages still contain raw wiki markup (`<noinclude>`, `{{gap}}`, `'''`), and Index pages are only book metadata. Together they are about 1,250 pages and under 0.3% of the corpus, which isn't worth writing a markup stripper for.

### D16. Drop forex and binary-options spam
- **Decision:** Drop any document that contains فاریکس (forex) or بائنری آپشن (binary option). The rule applies to every source.
- **Why:** After cleaning, 25,870 MADLAD documents (35.5% of MADLAD, 197 MB, about 13% of the whole corpus) were machine-translated trading spam. Keeping them would spend tokenizer merges on spam vocabulary and teach the Assignment 2 model to write spam.
- **Trade-off:** A few legitimate finance articles are lost as well.

### D17. Remove exact duplicates before counting boilerplate lines
- **Decision:** Drop exact duplicate documents first. Then remove lines that appear in 5 or more of the remaining distinct documents.
- **Why:** If boilerplate were counted first, a document copied 5 times would have all its lines removed as "boilerplate" and be reported under the wrong step.

### D18. Run the per-document cleaning in parallel
- **Decision:** Normalize, filter lines, filter spam and check length using a `multiprocessing.Pool` over batches of 20,000 documents. Deduplication and writing stay in one process, in the original order.
- **Why:** Single-process cleaning ran at about 1 MB/s (around 30 minutes). In parallel it runs at about 9.5 MB/s. Batches keep memory bounded, and keeping the original order keeps the output deterministic.

## Normalization

### D10. Apply NFC before mapping letters
- **Decision:** Run Unicode NFC first, then map character variants.
- **Why:** ئ (U+0626) decomposes into *Arabic* yeh plus hamza. If Arabic yeh were mapped to Urdu yeh first, ئ could no longer recompose.

### D11. Keep ZWNJ only between letters
- **Decision:** Keep U+200C when it sits between two letters, remove it anywhere else, and collapse repeats.
- **Why:** Urdu uses ZWNJ on purpose inside compound words, as in بے‌شمار, to keep them visually separate while they remain one word. At a word edge it has no effect, and it would turn `کتاب` and `کتاب‌` into two different tokens.

### D15. Base the normalization map on a character inventory
- **Decision:** Count the variant, invisible, digit and whitespace code points in a 30 MB sample of every source, then map only the variants that actually occur.
- **Map:**
  - ي and ى → ی
  - ك → ک
  - ه → ہ
  - ۀ → ۂ
  - ة → ۃ
  - Arabic presentation forms → base letters (NFKC), for example ﷺ → its full phrase
  - both Arabic digit sets → ASCII
- **Removed:**
  - tatweel
  - soft hyphen
  - ZWSP, ZWJ and BOM
  - LRM, RLM and ALM
  - the bidi embeddings and isolates
  - the invisible separator (U+2063)
- **Why the inventory added ة → ۃ:** Arabic teh marbuta appears up to 563 times per million characters (in Wikipedia), alongside the Urdu form ۃ, so it is the same kind of duplicate as yeh and kaf.
- **Kept as they are:** diacritics, honorific signs (U+0610–U+0614), Urdu punctuation, curly quotes and ornate parentheses. They are legitimate Urdu text.

### D12. Unify all digits to ASCII
- **Decision:** Map Arabic-Indic (U+0660–U+0669) and Extended Arabic-Indic (U+06F0–U+06F9) digits to 0–9.
- **Why:** The PDF asks us to pick one convention. ASCII digits are the most common form in web and news Urdu, and English text uses them too.

## Semester project: bilingual LM

### D19. LoRA instead of full fine-tuning
- **Decision:** Train LoRA adapters (rank 64 for CPT, 32 for SFT) on every attention and MLP projection, then merge them.
- **Why:** Full fine-tuning of 494 M parameters with AdamW needs about 8 GB for weights, gradients and optimizer state alone, more than the 6 GB GPU. LoRA on all linear layers fits with room for 1,024-token sequences, and merged checkpoints load like the original model.
- **Rejected:**
  - QLoRA: 4-bit quantisation saves memory the 0.5 B model does not need and slows each step; bitsandbytes support on Windows is also patchy.
  - Attention-only LoRA: CPT has to teach new lexical knowledge, which lives mostly in the MLPs.

### D20. Re-clean the Assignment 1 corpus for CPT
- **Decision:** Run `bilingual/data/clean_urdu.py` over the Assignment 1 splits: strip markup, URLs and e-mails, drop malformed Unicode and symbol noise, re-apply `normalize`, filter lines and documents by Urdu share, and remove exact and near-duplicates across splits.
- **Why:** The brief asks for HTML, noise and malformed-Unicode removal and deduplication. Assignment 1 deduplicated only exact copies within the training set; near-duplicates and cross-split copies would inflate validation perplexity gains.
- **Rejected:** A document Urdu-share threshold of 0.7. It dropped about 10% of valid Urdu Wikipedia biographies whose Latin-script names lower the share; 0.5 keeps them.

### D21. FineWeb as the English replay buffer
- **Decision:** 12,000 FineWeb `sample-10BT` documents with language score ≥ 0.95, mixed into CPT at 0–50% of tokens.
- **Why:** FineWeb is close to Qwen's own web pre-training distribution, so replaying it anchors the existing English ability, which is what a replay buffer is for. It streams without downloading the full dataset.
- **Rejected:** English Wikipedia: narrower in genre than the web text the model was trained on.

### D22. Equal token budget across the Urdu-share ablation
- **Decision:** All four Q1 runs (50/70/90/100% Urdu) train on the same 0.8 M tokens with identical hyperparameters and seed; only the mixture changes. Mixes take prefixes of the same shuffled streams.
- **Why:** Changing the budget with the share would confound "more Urdu" with "more training".

### D23. Pick the 70% Urdu mix for the final model
- **Decision:** `sft-cpt70` builds on `cpt-u70`.
- **Why:** It sits in the 20–30% English replay range the brief suggests; the Q1 ablation measures how much Urdu fluency the remaining English costs (see the report).

### D24. Curated evaluation prompts written from scratch
- **Decision:** 60 prompts in `bilingual/evaluation/prompts.jsonl` (QA, summarisation and translation, both languages), and SFT data with any word-trigram overlap removed.
- **Why:** Prompts taken from a public dataset could already be in Qwen's pre-training data or in our SFT sources.

### D25. Drop SFT examples longer than 1,024 tokens instead of truncating them
- **Decision:** Filter before training.
- **Why:** With loss on completions only, truncation cuts the reply, the only part that trains. Mostly long XL-Sum articles are affected.

### D26. Claude as the LLM judge
- **Decision:** Claude grades each reply on correctness, instruction following, fluency and language consistency (1-5) plus an overall 1-10, against the prompt and a reference answer. It does not see model names.
- **As run:** The reported scores were given by Claude Sonnet 5.6 in an interactive session, not by `bilingual/evaluation/judge.py` (which targets `claude-opus-5-5` through the API and was not run). Reply order was shuffled per prompt, the four replies to a prompt were seen together, replies over 500 characters were graded on their first 500, and no written rationales were kept. The judge had seen the automatic metrics and a few `sft-cpt70` replies beforehand.
- **Why:** It reads Urdu and needs no separate API key.

### D27. Train the ChatML token embeddings during SFT
- **Decision:** Make the `<|im_start|>` and `<|im_end|>` embedding rows trainable (`trainable_token_indices`) alongside the SFT LoRA adapters.
- **Why:** The first SFT models never stopped: every evaluation reply ran to the 256-token cap and looped, so 65–75% were flagged repetitive. The base model gives `<|im_end|>` about 1e-9 probability at the end of a reply (18–22 nats of loss); one stop token per example was not enough for LoRA on the projections to overcome that in 188 steps (still 9–11 nats, P ≈ 2e-4). Training the token row directly moves its (tied) output logit. In a 20-step pilot the held-out stop probability rose from 2e-4 to 7.5e-3. After full retraining, repetitive replies fell from 75% to 0% (`sft-direct`) and from 65% to 1.7% (`sft-cpt70`), and only 1–2 of 60 replies reach the length cap.
- **Rejected:**
  - A stronger `repetition_penalty` or `no_repeat_ngram_size`: hides the loop but the model still never ends its reply.
  - Training the whole embedding matrix: 136 M extra parameters, and updates every token's output logit.
  - Ending replies with `<|endoftext|>` instead: breaks the ChatML format shared with Qwen-Instruct.
