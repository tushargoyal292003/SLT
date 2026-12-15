"""Uni-Sign's translation metric, vendored so numbers match their reported ones exactly.
BLEU: their bundled sacrebleu (external_metrics/sacrebleu.py, tokenizer 13a, corpus-level).
ROUGE-L: the `rouge` pip package, F-measure x100. Copied from SLRT_metrics.py (commit eed438b)."""
from .external_metrics import sacrebleu


def sableu(references, hypotheses, tokenizer="13a"):
    bleu_scores = sacrebleu.corpus_bleu(sys_stream=hypotheses, ref_streams=[references], tokenize=tokenizer).scores
    return {"bleu" + str(n + 1): bleu_scores[n] for n in range(len(bleu_scores))}


def translation_performance(txt_ref, txt_hyp):
    from rouge import Rouge as SLT_Rouge
    try:
        scores = SLT_Rouge().get_scores(txt_hyp, txt_ref, avg=True)
        rouge_l = scores["rouge-l"]["f"] * 100
    except ValueError:
        # `rouge` raises on an empty hypothesis, which a model can emit (an eos-first decode). Its avg
        # is the mean of per-sentence F, so scoring sentence by sentence with 0 for an empty one gives
        # the same number whenever no hypothesis is empty, instead of losing the whole run.
        r = SLT_Rouge()
        f = []
        for h, t in zip(txt_hyp, txt_ref):
            try:
                f.append(r.get_scores(h, t)[0]["rouge-l"]["f"])
            except ValueError:
                f.append(0.0)
        n_empty = sum(1 for h in txt_hyp if not h.strip())
        print(f"[metrics] {n_empty} empty hypothesis(es) scored ROUGE-L 0")
        rouge_l = sum(f) / len(f) * 100
    bleu = sableu(txt_ref, txt_hyp, "13a")
    print(bleu); print(f"Rouge: {rouge_l:.2f}")
    return bleu, float(rouge_l)
