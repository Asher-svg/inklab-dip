"""Rank plausible character paths using an English word frequency prior."""

import math
import re
from collections import defaultdict
from difflib import get_close_matches
from functools import lru_cache

import numpy as np

WORD = re.compile(r"[a-zA-Z]+")
BEAM_WIDTH = 20


@lru_cache(maxsize=1)
def dictionary():
    from spellchecker import SpellChecker

    return SpellChecker(language="en", distance=1)


def word_cost(word, frequencies):
    """Bound the English preference so strong visual evidence can win."""
    if not word:
        return 0.0
    if len(word) == 1:
        return 0.4 if word.lower() in ("i", "a") else 2.3
    count = frequencies.get(word.lower(), 0)
    if count:
        return max(-0.2, 1.6 - 0.25 * math.log10(count))
    return min(9.0, 2.7 + 0.44 * len(word))


def decode_english(probabilities, alphabet):
    """Viterbi beam over CTC label sequences. Retain the raw reading separately.

    Future costs depend only on the unfinished word and previous label. Paths
    reaching that same state can be combined by keeping the better prefix.
    """
    frequencies = dictionary().word_frequency.dictionary
    costs = {"": 0.0}

    def cost(word):
        if word not in costs:
            costs[word] = word_cost(word, frequencies)
        return costs[word]

    # (text, unfinished word, last CTC label, log score)
    beam = [("", "", 0, 0.0)]
    candidates = np.argpartition(-probabilities, 3, axis=1)[:, :4]
    for row, top in zip(probabilities, candidates, strict=True):
        if row[0] > 0.965:
            if any(state[2] for state in beam):
                beam = [(text, word, 0, score) for text, word, _, score in beam]
            continue
        best = {}
        strongest = top[row[top].argmax()]
        for idx in top:
            prob = float(row[idx])
            if prob < 0.028 and idx != strongest:
                continue
            ch = alphabet[idx]
            delta = math.log(max(prob, 1e-12))
            for text, word, prev, prior in beam:
                score = prior + delta
                if idx == prev or idx == 0 or (ch == " " and text.endswith(" ")):
                    new, token = text, word
                elif ch.isalpha():
                    new, token = text + ch, word + ch
                else:
                    score -= cost(word)
                    new, token = text + ch, ""
                key = (token, idx)
                if key not in best or score > best[key][3]:
                    best[key] = new, token, idx, score
        # Charge part of the pending cost when pruning, so dropping spaces
        # cannot defer every word penalty until the end of the line.
        beam = sorted(
            best.values(), key=lambda x: x[3] - 0.7 * cost(x[1]), reverse=True
        )[:BEAM_WIDTH]
    return max(beam, key=lambda x: x[3] - cost(x[1]))[0].strip()


def tidy(lines):
    """Repair isolated slips only in longer words, never complete a cropped ending."""
    lexicon = dictionary()
    here = set()
    before = defaultdict(set)
    for line in lines:
        words = WORD.findall(line["text"].lower())
        for i, word in enumerate(words):
            if len(word) >= 9 and word in lexicon:
                here.add(word)
                if i + 1 < len(words) and len(words[i + 1]) >= 5:
                    before[words[i + 1]].add(word)
    for line in lines:
        draft = line["text"]

        def choose(match, draft=draft, edge=line["edge"]):
            token = match.group()
            if (
                not (6 <= len(token) <= 20 and (token.islower() or token.istitle()))
                or token in lexicon
            ):
                return token
            # Stronger evidence if the same phrase also appears elsewhere
            # on this page. Never use words from an earlier request.
            if len(token) >= 9:
                following = re.match(r"\s+([a-zA-Z]{5,})\b", draft[match.end() :])
                if following:
                    candidates = before.get(following[1].lower(), set())
                    repeats = get_close_matches(
                        token.lower(), candidates, n=2, cutoff=0.7
                    )
                    if len(repeats) == 1 and repeats[0][:2] == token[:2].lower():
                        return (
                            repeats[0].capitalize() if token.istitle() else repeats[0]
                        )
            if not token.islower():
                return token
            at_edge = edge and not draft[match.end() :].strip(" .,:!?")
            if len(token) >= 10:
                repeats = get_close_matches(token, here, n=2, cutoff=0.88)
                if len(repeats) == 1 and (not at_edge or len(repeats[0]) <= len(token)):
                    return repeats[0]
            if at_edge:
                return token
            matches = lexicon.candidates(token)
            if matches and len(matches) == 1:
                candidate = next(iter(matches))
                if lexicon[candidate] >= 200:
                    return candidate
            return token

        line["text"] = re.sub(r"(?<![\w'’/])[a-zA-Z]+(?![\w'’/])", choose, draft)
        if line["text"] != line["raw"] or line["edge"]:
            line["review"] = True
    return lines
