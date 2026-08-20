"""
pacute_tokenizer_poc.py

Proof-of-concept: evaluate a single open-source instruct model on real
pacute-bench GEN-format data under four inference-time tokenization schemes,
WITHOUT any retraining:

  1. canonical  - the model's normal tokenizer output
  2. random     - a random, more fine-grained re-segmentation of the same
                  text using ONLY tokens already in the model's vocabulary
                  (implements the algorithm from Zheng et al. 2025,
                  "Broken Tokens?", Appendix A)
  3. char       - character-level segmentation (each character encoded
                  individually, falling back to the tokenizer's own
                  byte/subword handling when a bare character isn't a
                  single vocab entry)
  4. syllable   - Filipino syllable-level segmentation, backed by the real
                  UP Diksiyonaryong Filipino syllable list that ships with
                  pacute-bench (data/corpora/pacute_data/syllables.jsonl,
                  ~14.5k root-word entries). Words not in that dictionary
                  (mostly inflected/derived forms -- e.g. "kumain" isn't in
                  there, only the root "kain" would be) fall back to a
                  rough rule-of-thumb (C)(C)V(C) heuristic splitter. Either
                  way, if the resulting syllable isn't a single token in the
                  model's vocabulary, that syllable falls back further to
                  character-level encoding.

DATA SCHEMA (confirmed against the actual repo, not guessed):
  pacute-bench/data/benchmarks/*.jsonl comes in three different shapes:

  (A) composition_gen, manipulation_gen, morphological_extraction_gen,
      morphological_production_gen, syllabification_gen:
        {"category": ..., "subcategory": ..., "id": ...,
         "prompts": [{"text_en": ..., "text_tl": ...}],
         "label": <gold answer string>}

  (B) langgame_gen, cute_gen, multi_digit_addition_gen:
        {"question": ..., "answer": <gold answer string>, "id": ...}
      (no English/Filipino split -- these are language-agnostic/control tasks)

  (C) hierarchical_gen:
        {"level": ..., "category": ..., "subcategory": ..., "id": ...,
         "prompt_en": ..., "prompt_tl": ..., "answer": <gold answer string>,
         "word": ..., "metadata": {...}}

  The corresponding *_mcq.jsonl files use a DIFFERENT schema again (a letter
  label + an options/choice list) and are meant for log-prob scoring, not
  generation -- this script only handles the *_gen files. Passing an *_mcq
  file will raise a clear error rather than silently scoring nonsense.

QWEN3 / THINKING MODELS:
  Qwen3 and similar reasoning models can emit a <think>...</think> block
  before the actual answer. This script handles that in two ways:
    - `--enable-thinking off|on|auto` controls it via the chat template's
      enable_thinking flag (off by default, for faster + more directly
      scorable output). It's a no-op on tokenizers that don't support the
      kwarg (Qwen2.5, Llama, etc.) -- no error, just ignored.
    - Scoring always strips a completed <think>...</think> block before
      comparing to gold, regardless of the flag above (in case the template
      still emits an empty pair, or you turn thinking on). If generation
      hits <think> but never reaches </think>, that's a sign --max-new-tokens
      is too small for the reasoning trace to finish -- the record is
      flagged `truncated_mid_think: true` in --save-predictions and counted
      in the `trunc` column of the results table, so you can tell "the model
      was wrong" apart from "the model never got the chance to answer."
  If you turn thinking on, bump --max-new-tokens well above the default
  (256+) -- the script will warn you if it looks too small.

Usage:
    pip install torch transformers accelerate
    git clone https://github.com/raileymontalan/pacute-bench.git

    python pacute_tokenizer_poc.py \
        --model Qwen/Qwen2.5-14B-Instruct \
        --repo-dir ./pacute-bench \
        --benchmark composition_gen manipulation_gen morphological_extraction_gen \
                    morphological_production_gen syllabification_gen \
        --lang en \
        --max-samples 50 \
        --schemes canonical random char syllable \
        --save-predictions preds.jsonl

    # multiple --benchmark values load the model ONCE and reuse it across all
    # of them, then print a per-benchmark table plus a combined summary table
    # at the end (exact match % and contains match %, benchmark x scheme).
"""

import argparse
import json
import os
import random
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


GEN_BENCHMARKS = [
    "composition_gen",
    "manipulation_gen",
    "morphological_extraction_gen",
    "morphological_production_gen",
    "syllabification_gen",
    "hierarchical_gen",
    "langgame_gen",
    "cute_gen",
    "multi_digit_addition_gen",
]


# ---------------------------------------------------------------------------
# Vocabulary helpers
# ---------------------------------------------------------------------------

def build_vocab(tokenizer):
    """Returns (vocab_set, vocab_to_id) over the tokenizer's internal token
    strings (i.e. the strings produced by tokenizer.tokenize(), which include
    markers like 'Ġ' for byte-level BPE tokenizers)."""
    vocab_to_id = tokenizer.get_vocab()
    vocab_set = set(vocab_to_id.keys())
    return vocab_set, vocab_to_id


def detect_space_marker(tokenizer):
    """Auto-detects this tokenizer's marker for "this token starts with a
    space" -- 'Ġ' for GPT2/Qwen/Llama-style byte-level BPE, '▁' for
    SentencePiece-style tokenizers. Works by diffing tokenize(" x") against
    tokenize("x"). Returns None if no such marker is detected (some
    tokenizers handle word boundaries differently) -- callers should fall
    back to a marker-agnostic strategy in that case.
    """
    with_space = tokenizer.tokenize(" x")
    without_space = tokenizer.tokenize("x")
    if with_space and without_space:
        w, wo = with_space[0], without_space[0]
        if w != wo and w.endswith(wo):
            return w[: len(w) - len(wo)]
    return None


# ---------------------------------------------------------------------------
# Scheme 1: canonical
# ---------------------------------------------------------------------------

def encode_canonical(text, tokenizer, **_):
    return tokenizer.encode(text, add_special_tokens=False)


# ---------------------------------------------------------------------------
# Scheme 2: random non-canonical (finer-grained), same vocabulary
# Implements Zheng et al. 2025 Appendix A: uniformly sample a segmentation
# strictly finer than the canonical one, for each canonical token independently.
# ---------------------------------------------------------------------------

def _random_finer_tokenization(token_str, vocab_set):
    """Given one canonical token's internal string, return a list of internal
    token strings (each in vocab_set) that concatenate back to token_str,
    sampled uniformly among segmentations strictly finer than [token_str]
    itself. If no finer segmentation exists, returns [token_str] unchanged."""
    n = len(token_str)
    memo = {}

    def count_segments(start):
        if start == n:
            return 1
        if start in memo:
            return memo[start]
        total = 0
        for end in range(start + 1, n + 1):
            if token_str[start:end] in vocab_set:
                total += count_segments(end)
        memo[start] = total
        return total

    def build_segments(start):
        if start == n:
            return []
        cands = []
        for end in range(start + 1, n + 1):
            sub = token_str[start:end]
            if sub in vocab_set:
                c = count_segments(end)
                if c > 0:
                    cands.append((sub, end, c))
        chosen_sub, chosen_end, _ = random.choices(
            cands, weights=[c for *_, c in cands], k=1
        )[0]
        return [chosen_sub] + build_segments(chosen_end)

    # Top level: exclude the whole-token candidate (end == n) so we're forced
    # into a strictly finer segmentation, if any alternative exists.
    top_cands = []
    for end in range(1, n):  # end < n on purpose
        sub = token_str[0:end]
        if sub in vocab_set:
            c = count_segments(end)
            if c > 0:
                top_cands.append((sub, end, c))

    if not top_cands:
        return [token_str]  # can't be split any finer with this vocabulary

    chosen_sub, chosen_end, _ = random.choices(
        top_cands, weights=[c for *_, c in top_cands], k=1
    )[0]
    return [chosen_sub] + build_segments(chosen_end)


def encode_random(text, tokenizer, vocab_set, vocab_to_id, **_):
    canonical_tokens = tokenizer.tokenize(text)
    out_ids = []
    for tok in canonical_tokens:
        for piece in _random_finer_tokenization(tok, vocab_set):
            out_ids.append(vocab_to_id[piece])
    return out_ids


# ---------------------------------------------------------------------------
# Scheme 3: character-level
# ---------------------------------------------------------------------------

def encode_char_level(text, tokenizer, vocab_to_id=None, space_marker=None, **_):
    """Splits each canonical token's internal string into single characters,
    looking each up in vocab directly; falls back to the tokenizer's own
    encode() for characters that aren't standalone vocab entries. If the
    character in question IS the tokenizer's space marker (e.g. 'Ġ') and
    that marker isn't itself a standalone vocab entry, we encode an actual
    space character instead -- feeding the marker glyph itself to encode()
    would be meaningless (it's an internal display convention, not real
    text the tokenizer knows how to interpret as raw input)."""
    if vocab_to_id is None:
        vocab_to_id = tokenizer.get_vocab()
    canonical_tokens = tokenizer.tokenize(text)
    ids = []
    for tok in canonical_tokens:
        for ch in tok:
            if ch in vocab_to_id:
                ids.append(vocab_to_id[ch])
            elif space_marker and ch == space_marker:
                ids.extend(tokenizer.encode(" ", add_special_tokens=False))
            else:
                ids.extend(tokenizer.encode(ch, add_special_tokens=False))
    return ids


# ---------------------------------------------------------------------------
# Scheme 4: syllable-level (real dictionary + Filipino heuristic fallback)
# ---------------------------------------------------------------------------

_VOWELS = set("aeiouAEIOU")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+|[^A-Za-zÀ-ÿ]+")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Populated by load_syllable_dict(); tracked so you can see fallback rate.
_SYLLABLE_FALLBACK_COUNT = {"dict_hits": 0, "heuristic_fallbacks": 0}


def load_syllable_dict(path):
    """Loads pacute-bench's real syllable dictionary (from the UP
    Diksiyonaryong Filipino) if available. Returns {} if the file isn't
    found -- callers should treat that as "use the heuristic for everything"
    and print a warning."""
    d = {}
    if not path or not os.path.exists(path):
        return d
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            w = entry.get("normalized_word")
            syl = entry.get("normalized_syllable_list")
            if w and syl:
                d[w.lower()] = syl
    return d


def _heuristic_syllabify(word):
    """Rough (C)(C)V(C) heuristic syllabifier, used ONLY when a word isn't in
    the real syllable dictionary (typically inflected/derived forms, since
    the dictionary is root-word-oriented). NOT linguistically rigorous:
      - VV (no consonants between vowels): split between the two vowels.
      - VCV (1 consonant between vowels): split before the consonant.
      - VCCV (2 consonants between vowels): split between the consonants.
      - VCCCV+ (3+ consonants): split after the first consonant.
    """
    vowel_idx = [i for i, c in enumerate(word) if c in _VOWELS]
    if len(vowel_idx) <= 1:
        return [word]

    split_points = []
    for a, b in zip(vowel_idx, vowel_idx[1:]):
        n_consonants = b - a - 1
        if n_consonants == 0:
            split_points.append(b)
        elif n_consonants == 1:
            split_points.append(a + 1)
        else:  # 2 or 3+ consonants
            split_points.append(a + 2)

    syllables = []
    prev = 0
    for sp in split_points:
        syllables.append(word[prev:sp])
        prev = sp
    syllables.append(word[prev:])
    return [s for s in syllables if s]


def syllabify_filipino(word, syllable_dict=None):
    if syllable_dict:
        real = syllable_dict.get(word.lower())
        if real:
            _SYLLABLE_FALLBACK_COUNT["dict_hits"] += 1
            return real
    _SYLLABLE_FALLBACK_COUNT["heuristic_fallbacks"] += 1
    return _heuristic_syllabify(word)


def encode_syllable_level(text, tokenizer, vocab_to_id=None, syllable_dict=None,
                           space_marker=None, **_):
    """Syllable-level encoding, built on top of the tokenizer's own canonical
    tokenization -- NOT raw-text regex splitting -- specifically so leading
    spaces are handled the same correct way as the random/char schemes.

    Algorithm:
      1. Get canonical tokens via tokenizer.tokenize(text). Each one either
         starts with the space marker (word-initial) or doesn't (continues
         the previous word/token).
      2. Walk the canonical tokens, gluing consecutive alphabetic
         continuation tokens back into whole orthographic words (a word can
         span >1 canonical token, e.g. "Ġinay" + "os").
      3. Syllabify each reconstructed word (real dictionary, heuristic
         fallback -- see syllabify_filipino).
      4. Re-encode each syllable. ONLY the first syllable of a word that was
         itself word-initial gets the leading space reattached; every other
         syllable is encoded bare, matching how BPE naturally handles
         mid-word continuations.
      5. Non-alphabetic tokens (punctuation, pure whitespace, digits) pass
         through completely unchanged -- we're only touching the tokenization
         of actual Filipino word content.

    If this tokenizer's space marker can't be auto-detected, falls back to
    a simpler raw-text approach (see _encode_syllable_level_fallback) --
    which does NOT correctly preserve word-initial vs mid-word token
    distinctions. A warning is printed once from main() when this happens.
    """
    if vocab_to_id is None:
        vocab_to_id = tokenizer.get_vocab()
    if space_marker is None:
        return _encode_syllable_level_fallback(text, tokenizer, vocab_to_id, syllable_dict)

    canonical_tokens = tokenizer.tokenize(text)
    ids = []
    i, n = 0, len(canonical_tokens)

    while i < n:
        tok = canonical_tokens[i]
        has_leading_space = tok.startswith(space_marker)
        plain = tok[len(space_marker):] if has_leading_space else tok

        if not plain or not plain.isalpha():
            # punctuation / pure-space / digit token -> pass through as-is
            ids.append(vocab_to_id[tok])
            i += 1
            continue

        # Glue together consecutive continuation tokens (no leading space
        # marker, purely alphabetic) to reconstruct the whole word.
        word_chars = plain
        j = i + 1
        while j < n:
            nxt = canonical_tokens[j]
            if nxt.startswith(space_marker) or not nxt.isalpha():
                break
            word_chars += nxt
            j += 1

        for k, syl in enumerate(syllabify_filipino(word_chars, syllable_dict)):
            piece_text = (" " + syl) if (k == 0 and has_leading_space) else syl
            candidate_ids = tokenizer.encode(piece_text, add_special_tokens=False)
            if len(candidate_ids) == 1:
                ids.extend(candidate_ids)
            else:
                # Not a single token in the model's vocab -> fall back to
                # character-level encoding for this syllable only.
                ids.extend(encode_char_level(piece_text, tokenizer, vocab_to_id, space_marker))
        i = j
    return ids


def _encode_syllable_level_fallback(text, tokenizer, vocab_to_id, syllable_dict):
    """Used only when detect_space_marker() couldn't identify this
    tokenizer's space convention. Regex-splits raw text into word/non-word
    spans and encodes each independently. NOTE: this does NOT correctly
    preserve word-initial vs mid-word leading-space distinctions -- every
    word's first syllable gets encoded bare (no leading space), which may
    not match how this tokenizer represents word-initial tokens. Treat
    syllable-scheme results as less reliable when this path is in use."""
    ids = []
    for match in _WORD_RE.finditer(text):
        span = match.group()
        if not span[0].isalpha():
            ids.extend(tokenizer.encode(span, add_special_tokens=False))
            continue

        for syl in syllabify_filipino(span, syllable_dict):
            candidate_ids = tokenizer.encode(syl, add_special_tokens=False)
            if len(candidate_ids) == 1:
                ids.extend(candidate_ids)
            else:
                ids.extend(encode_char_level(syl, tokenizer, vocab_to_id))
    return ids


SCHEMES = {
    "canonical": encode_canonical,
    "random": encode_random,
    "char": encode_char_level,
    "syllable": encode_syllable_level,
}


# ---------------------------------------------------------------------------
# Data loading (matches the ACTUAL pacute-bench schemas -- see docstring)
# ---------------------------------------------------------------------------

def load_jsonl(path, max_samples=None):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
            if max_samples and len(samples) >= max_samples:
                break
    return samples


def extract_fields(sample, lang="en"):
    """Returns (instruction_text, gold_answer) for any of the three GEN
    schemas found in pacute-bench/data/benchmarks/*.jsonl."""
    if "prompts" in sample:
        # Schema A: composition, manipulation, morphological_*, syllabification
        p = sample["prompts"][0]
        instruction = p.get(f"text_{lang}") or p.get("text_en")
        gold = sample.get("label")
    elif "prompt_en" in sample or "prompt_tl" in sample:
        # Schema C: hierarchical
        instruction = sample.get(f"prompt_{lang}") or sample.get("prompt_en")
        gold = sample.get("answer")
    elif "question" in sample:
        # Schema B: langgame, cute, multi_digit_addition (no lang variants)
        instruction = sample["question"]
        gold = sample.get("answer")
    else:
        instruction, gold = None, None
    return instruction, gold


# ---------------------------------------------------------------------------
# Generation + scoring
# ---------------------------------------------------------------------------

def generate_from_ids(model, tokenizer, input_ids, max_new_tokens, device):
    input_tensor = torch.tensor([input_ids], device=device)
    attn = torch.ones_like(input_tensor)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    with torch.no_grad():
        out = model.generate(
            input_ids=input_tensor,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    gen_ids = out[0][input_tensor.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def strip_thinking(text):
    """Strips a Qwen3-style <think>...</think> reasoning block from a
    generation before scoring. Returns (scored_text, was_truncated_mid_think).

    If <think> appears without a matching </think>, the generation was cut
    off by max_new_tokens before the model ever reached its answer -- in that
    case we return the raw text unchanged (there's nothing reliable to strip)
    and flag it, so you can tell "wrong answer" apart from "ran out of
    budget while still reasoning" when reading results.
    """
    if "<think>" in text and "</think>" not in text:
        return text, True
    cleaned = _THINK_RE.sub("", text).strip()
    return cleaned, False


def normalize_label(s):
    """Matches pacute-bench's own normalization for label comparison:
    leading/trailing dashes stripped (affix markers like 'mapang-', '-um-',
    '-in' aren't expected verbatim), lowercased, whitespace-trimmed."""
    return str(s).strip().strip("-").strip().lower()


def exact_match(pred, gold):
    return normalize_label(pred) == normalize_label(gold)


def contains_match(pred, gold):
    return normalize_label(gold) in normalize_label(pred)


def prefix_match(pred, gold):
    return normalize_label(pred).startswith(normalize_label(gold))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_prompt_text(tokenizer, instruction, enable_thinking=None):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer directly and concisely.",
        },
        {"role": "user", "content": instruction},
    ]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if enable_thinking is not None:
        try:
            # Qwen3's chat template accepts enable_thinking. Older templates
            # (Qwen2.5, Llama, etc.) don't recognize the kwarg at all.
            return tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(messages, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--repo-dir", default="./pacute-bench",
        help="Path to a cloned raileymontalan/pacute-bench checkout",
    )
    parser.add_argument(
        "--benchmark", nargs="+", default=["morphological_extraction_gen"], choices=GEN_BENCHMARKS,
        help="One or more *_gen benchmark files to load from <repo-dir>/data/benchmarks/. "
             "The model is loaded once and reused across all of them.",
    )
    parser.add_argument(
        "--data", default=None,
        help="Explicit path to a single jsonl file, overrides --repo-dir/--benchmark. "
             "Only usable with a single benchmark at a time.",
    )
    parser.add_argument("--lang", default="en", choices=["en", "tl"])
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument(
        "--schemes", nargs="+", default=["canonical", "random", "char", "syllable"],
        choices=list(SCHEMES.keys()),
    )
    parser.add_argument("--seed", type=int, default=1859)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument(
        "--save-predictions", default=None,
        help="Path to write a jsonl with every (scheme, id, instruction, gold, "
             "prediction, correct) record -- for error analysis.",
    )
    parser.add_argument(
        "--print-examples", type=int, default=5,
        help="Print the first N samples' raw generations to stdout for a quick look "
             "(0 to disable). Uses repr() so truncation/whitespace issues are visible.",
    )
    parser.add_argument(
        "--enable-thinking", choices=["auto", "on", "off"], default="off",
        help="Controls Qwen3-style <think>...</think> reasoning mode via the chat "
             "template's enable_thinking flag. 'off' (default): disables it for "
             "faster, directly-scorable output. 'on': forces it on -- make sure "
             "--max-new-tokens is generous (256+), otherwise generations get cut "
             "off mid-thought before reaching an answer. 'auto': doesn't pass the "
             "flag at all, so the tokenizer's own default applies. Ignored (no "
             "effect, no error) by tokenizers whose chat template doesn't support it.",
    )
    args = parser.parse_args()

    thinking_map = {"auto": None, "on": True, "off": False}
    enable_thinking = thinking_map[args.enable_thinking]
    if enable_thinking is True and args.max_new_tokens < 256:
        print(
            f"WARNING: --enable-thinking on with --max-new-tokens {args.max_new_tokens} "
            "is likely too small -- reasoning traces alone often run into the hundreds "
            "of tokens, and generations that never reach </think> will be scored as "
            "wrong (flagged as truncated_mid_think in --save-predictions) rather than "
            "reflecting the model's actual answer. Consider --max-new-tokens 256 or higher."
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.data:
        benchmark_paths = [(os.path.splitext(os.path.basename(args.data))[0], args.data)]
    else:
        benchmark_paths = [
            (b, os.path.join(args.repo_dir, "data", "benchmarks", f"{b}.jsonl"))
            for b in args.benchmark
        ]

    for _, path in benchmark_paths:
        if "_mcq" in os.path.basename(path):
            print(
                "This script only handles *_gen files (free-form generation, scored "
                "via exact/contains/prefix match). *_mcq files use a letter-label + "
                "options schema meant for log-prob scoring -- see pacute-bench's README.",
                file=sys.stderr,
            )
            sys.exit(1)

    syllables_path = os.path.join(args.repo_dir, "data", "corpora", "pacute_data", "syllables.jsonl")
    syllable_dict = load_syllable_dict(syllables_path)
    if "syllable" in args.schemes and not syllable_dict:
        print(
            f"WARNING: real syllable dictionary not found at {syllables_path}. "
            "Falling back to the heuristic syllabifier for every word."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model {args.model} on {device} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map=device
    )
    model.eval()

    vocab_set, vocab_to_id = build_vocab(tokenizer)

    space_marker = detect_space_marker(tokenizer)
    print(f"Detected space marker: {space_marker!r}")
    print(f"  tokenize(' inayos') -> {tokenizer.tokenize(' inayos')}")
    print(f"  tokenize('inayos')  -> {tokenizer.tokenize('inayos')}")
    if space_marker is None and "syllable" in args.schemes:
        print(
            "WARNING: could not auto-detect this tokenizer's space marker. The "
            "syllable scheme will fall back to a simpler raw-text approach that "
            "does NOT correctly preserve word-initial vs mid-word token "
            "distinctions -- treat syllable results with extra caution for this model."
        )
    print()

    all_results = {}          # {benchmark_name: {scheme: {"exact":..,"contains":..,"prefix":..,"n":..}}}
    all_prediction_records = []

    for bench_name, data_path in benchmark_paths:
        print(f"\n{'=' * 70}\nBenchmark: {bench_name}  ({data_path})\n{'=' * 70}")

        samples = load_jsonl(data_path, max_samples=args.max_samples)
        if not samples:
            print(f"No samples loaded from {data_path}, skipping.", file=sys.stderr)
            continue

        first_inp, first_tgt = extract_fields(samples[0], lang=args.lang)
        if first_inp is None or first_tgt is None:
            print(f"Could not parse schema for {data_path}. First record's keys:")
            print(f"  {list(samples[0].keys())}")
            print("Skipping this benchmark.")
            continue

        print(f"Loaded {len(samples)} samples")
        print(f"Example instruction ({args.lang}): {first_inp}")
        print(f"Example gold answer: {first_tgt}\n")

        results = {scheme: {"exact": 0, "contains": 0, "prefix": 0, "n": 0, "truncated_mid_think": 0} for scheme in args.schemes}

        for i, sample in enumerate(samples):
            instruction, gold = extract_fields(sample, lang=args.lang)
            if instruction is None or gold is None:
                continue

            prompt_text = build_prompt_text(tokenizer, instruction, enable_thinking=enable_thinking)

            for scheme in args.schemes:
                encode_fn = SCHEMES[scheme]
                input_ids = encode_fn(
                    prompt_text, tokenizer,
                    vocab_set=vocab_set, vocab_to_id=vocab_to_id, syllable_dict=syllable_dict,
                    space_marker=space_marker,
                )
                raw_pred = generate_from_ids(model, tokenizer, input_ids, args.max_new_tokens, device)
                pred, truncated_mid_think = strip_thinking(raw_pred)
                is_correct = exact_match(pred, gold)

                r = results[scheme]
                r["n"] += 1
                r["exact"] += is_correct
                r["contains"] += contains_match(pred, gold)
                r["prefix"] += prefix_match(pred, gold)
                r["truncated_mid_think"] += truncated_mid_think

                all_prediction_records.append({
                    "benchmark": bench_name,
                    "id": sample.get("id"),
                    "scheme": scheme,
                    "instruction": instruction,
                    "gold": gold,
                    "raw_prediction": raw_pred,
                    "prediction": pred,
                    "truncated_mid_think": truncated_mid_think,
                    "num_input_tokens": len(input_ids),
                    "exact_match": bool(is_correct),
                })

                if i < args.print_examples:
                    print(f"  [{scheme}] id={sample.get('id')} tokens={len(input_ids)}")
                    print(f"    gold: {gold!r}")
                    if truncated_mid_think:
                        print(f"    pred: (truncated mid-<think>, raw={raw_pred!r})")
                    else:
                        print(f"    pred: {pred!r}")

            if i < args.print_examples:
                print()

            if (i + 1) % 10 == 0:
                print(f"  ... {i + 1}/{len(samples)} samples done")

        all_results[bench_name] = results

        print(f"\n--- Results: {bench_name} ---")
        print(f"{'scheme':<12} {'n':>5} {'exact':>8} {'contains':>10} {'prefix':>8} {'trunc':>7}")
        for scheme in args.schemes:
            r = results[scheme]
            n = max(r["n"], 1)
            print(
                f"{scheme:<12} {r['n']:>5} "
                f"{r['exact'] / n:>8.1%} {r['contains'] / n:>10.1%} {r['prefix'] / n:>8.1%} "
                f"{r['truncated_mid_think']:>7}"
            )

    if args.save_predictions:
        with open(args.save_predictions, "w", encoding="utf-8") as f:
            for rec in all_prediction_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"\nWrote {len(all_prediction_records)} prediction records to {args.save_predictions}")

    if len(all_results) > 1:
        print("\n" + "=" * 70)
        print("=== Combined summary: exact match % ===")
        header = f"{'benchmark':<32}" + "".join(f"{s:>12}" for s in args.schemes)
        print(header)
        for bench_name, results in all_results.items():
            row = f"{bench_name:<32}"
            for scheme in args.schemes:
                r = results[scheme]
                n = max(r["n"], 1)
                row += f"{r['exact'] / n:>11.1%} "
            print(row)

        print("\n=== Combined summary: contains match % ===")
        print(header)
        for bench_name, results in all_results.items():
            row = f"{bench_name:<32}"
            for scheme in args.schemes:
                r = results[scheme]
                n = max(r["n"], 1)
                row += f"{r['contains'] / n:>11.1%} "
            print(row)

    if "syllable" in args.schemes:
        hits = _SYLLABLE_FALLBACK_COUNT["dict_hits"]
        misses = _SYLLABLE_FALLBACK_COUNT["heuristic_fallbacks"]
        total = hits + misses
        if total:
            print(
                f"\n[syllable scheme] real-dictionary hits: {hits}/{total} "
                f"({hits / total:.1%}), heuristic fallbacks: {misses}/{total} "
                f"({misses / total:.1%})"
            )


if __name__ == "__main__":
    main()