"""The organizers' scoring (evaluation_code/Evaluation_Colab.ipynb, function `evaluate`), unchanged in substance:
ASR CER on Myanmar with their per-language normalisation, corpus BLEU (13a for English, no tokenisation for Korean),
chrF++ (word_order=2).  Input: reference rows {id, my, en, ko} and predictions {id: {"asr": .., "en": .., "ko": ..}}.
"""
import unicodedata

from jiwer import cer
from sacrebleu.metrics import BLEU, CHRF


def normalize_my(text, language):
    form = "NFKC" if language == "en" else "NFC"
    text = unicodedata.normalize(form, str(text or ""))
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P") and (language != "en" or not unicodedata.category(c).startswith("Z")))


def normalize_ko(text):
    return " ".join(unicodedata.normalize("NFC", str(text or "")).split())


def score(refs, preds, language):
    bleu = BLEU(tokenize="13a", effective_order=True) if language == "en" else BLEU(tokenize="none")
    chrf = CHRF(word_order=2)
    tr, th, ar, ah = [], [], [], []
    for ref in refs:
        p = preds.get(ref["id"])
        if not p:
            continue
        t = p.get(language)
        if isinstance(t, str) and ref.get(language):
            r, h = str(ref[language]), t
            if language == "ko":
                r, h = normalize_ko(r), normalize_ko(h)
            tr.append(r)
            th.append(h)
        asr = p.get("asr")
        if isinstance(asr, str) and normalize_my(ref.get("my"), language):
            if language == "ko" or asr.strip():
                ar.append(normalize_my(ref["my"], language))
                ah.append(normalize_my(asr, language))
    return {"n": len(refs), "asr_scored": len(ar), "translation_scored": len(tr),
            "cer": cer(ar, ah) if ar else None,
            "bleu": bleu.corpus_score(th, [tr]).score if tr else None,
            "chrf++": chrf.corpus_score(th, [tr]).score if tr else None}


def report(refs, preds, tag=""):
    out = {}
    for lang in ("en", "ko"):
        s = score(refs, preds, lang)
        out[lang] = s
        cer_s = "%.4f" % s["cer"] if s["cer"] is not None else "-"
        bleu_s = "%.2f" % s["bleu"] if s["bleu"] is not None else "-"
        chrf_s = "%.2f" % s["chrf++"] if s["chrf++"] is not None else "-"
        print("%-28s %s | CER %s | BLEU %s | chrF++ %s | n %d/%d" % (tag, lang, cer_s, bleu_s, chrf_s, s["asr_scored"], s["n"]), flush=True)
    return out
