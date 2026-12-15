#!/usr/bin/env python3
"""E18: token lists that are not built from OpenASL, and how much of each test set they cover.

    python3 -m unisign.vocab_lists --h2s-labels-dir data/how2sign_labels --out-dir results/conf/e18

Lists (sorted mT5 ids, the format load_model(keep_ids=...) and eval_openasl --keep-ids take). Every
list gets pad/eos/unk, the encoder prefix, and the 160 ASCII single-character pieces (with and
without the leading "▁"; 16 of them are missing from the shipped OpenASL list):

  openasl_traindev   the shipped list's recipe (unisign/vocab_census.py) plus the 160 pieces
  h2s                How2Sign train text only
  ascii_all          every mT5 piece made only of printable ASCII (about 116,000)
  h2s_brown          How2Sign train text plus the Brown corpus (NLTK, 1.16 M words, 15 genres)

Coverage counts a test token as missed when its id is not in the list. Tokens are counted with
add_special_tokens=True (the trailing eos), which is how the 55 of 20,883 OpenASL figure was made.
How2Sign labels come from Uni-Sign's GitHub repo (data/How2Sign/labels.{train,test}); its repo has
no dev split, so the How2Sign list uses train only.
"""
import argparse
import gzip
import json
import os
import pickle

from transformers import AutoTokenizer

PREFIX = "Translate sign language video to English: "


def texts_of(path):
    d = pickle.load(gzip.open(path, "rb"))
    return [v["text"] if isinstance(v, dict) else str(v) for v in d.values()]


def ids_of(tok, texts):
    return tok(texts, add_special_tokens=True)["input_ids"]


def read_brown(folder):
    """Brown corpus as plain sentences: one sentence per line of word/tag pairs, tags dropped."""
    out = []
    for f in sorted(os.listdir(folder)):
        if len(f) != 4 or not f[:2].isalpha():  # ca01 ... cr09; skips README, CONTENTS, cats.txt
            continue
        for line in open(os.path.join(folder, f)):
            words = [w.rsplit("/", 1)[0] for w in line.split()]
            if words:
                out.append(" ".join(words).replace("``", '"').replace("''", '"'))
    return out


def coverage(rows, keep):
    tot = sum(len(r) for r in rows)
    miss = sum(1 for r in rows for i in r if i not in keep)
    sent = sum(1 for r in rows if any(i not in keep for i in r))
    return {"tokens": tot, "missed_tokens": miss, "sentences": len(rows), "sentences_with_miss": sent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt5", default="weights/mt5-base")
    ap.add_argument("--oa-labels-dir", default="data/openasl_labels")
    ap.add_argument("--h2s-labels-dir", default="data/how2sign_labels")
    ap.add_argument("--brown-dir", default=os.path.expanduser("~/nltk_data/corpora/brown"),
                    help="NLTK's Brown corpus folder (nltk.download('brown')); read directly, nltk not needed")
    ap.add_argument("--out-dir", default="results/conf/e18")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.mt5, legacy=False)
    pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
    is_ascii = lambda p: bool(p) and all(32 <= ord(c) < 127 for c in p.replace("▁", " "))
    singles = {i for i, p in enumerate(pieces) if is_ascii(p) and len(p.replace("▁", "")) == 1}
    base = {0, 1, 2} | set(ids_of(tok, [PREFIX])[0])

    oa = {s: ids_of(tok, texts_of(os.path.join(a.oa_labels_dir, f"labels.{s}"))) for s in ("train", "dev", "test")}
    h2s = {s: ids_of(tok, texts_of(os.path.join(a.h2s_labels_dir, f"labels.{s}"))) for s in ("train", "test")}
    brown_text = read_brown(a.brown_dir)
    brown_ids = ids_of(tok, brown_text)

    used = lambda *groups: {i for g in groups for r in g for i in r}
    raw = {
        "openasl_traindev": used(oa["train"], oa["dev"]) | base,
        "h2s": used(h2s["train"]) | base,
        "ascii_all": {i for i, p in enumerate(pieces) if is_ascii(p)} | base,
        "h2s_brown": used(h2s["train"], brown_ids) | base,
    }

    shipped = set(json.load(open(os.path.join(a.mt5 + "-openasl-pruned-26025", "keep_ids.json"))))
    os.makedirs(a.out_dir, exist_ok=True)
    report = {"singles_added": len(singles),
              "singles_missing_from_shipped": len(singles - shipped),
              "brown_sentences": len(brown_text),
              "check_shipped_equals_openasl_traindev_recipe": shipped == raw["openasl_traindev"],
              "lists": {}}
    for name, keep in raw.items():
        full = sorted(keep | singles)
        json.dump(full, open(os.path.join(a.out_dir, f"keep_{name}.json"), "w"))
        report["lists"][name] = {
            "size": len(full), "size_before_singles": len(keep),
            "openasl_test": coverage(oa["test"], set(full)),
            "h2s_test": coverage(h2s["test"], set(full)),
            # the ask's numbers, on the list as it is without the added single pieces
            "openasl_test_before_singles": coverage(oa["test"], keep),
            "h2s_test_before_singles": coverage(h2s["test"], keep),
        }
    json.dump(report, open(os.path.join(a.out_dir, "coverage.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
