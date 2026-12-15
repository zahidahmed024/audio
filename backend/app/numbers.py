"""Spell out numbers as Bangla or Hindi words before speech.

The voice models read digits poorly. In a test across five voices, SPRING F5
said "৩০" wrongly every time but "ত্রিশ" correctly every time. Bangla and Hindi
have a separate word for every number from 1 to 99, so the words below are a
table, not built from parts. Larger numbers use the Indian system (hundred,
thousand, lakh, crore). A number from 1100 to 1999 is read the way years are
said ("উনিশশো একাত্তর", "उन्नीस सौ इकहत्तर").

English text is left alone: the English models read digits well enough.
"""

from __future__ import annotations

import re
import unicodedata


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


BN_0_99 = [_nfc(w) for w in (
    "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় "
    "দশ এগারো বারো তেরো চোদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ "
    "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ ঊনত্রিশ "
    "ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ ঊনচল্লিশ "
    "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ ঊনপঞ্চাশ "
    "পঞ্চাশ একান্ন বাহান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন ঊনষাট "
    "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি ঊনসত্তর "
    "সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর ঊনআশি "
    "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি অষ্টাশি ঊননব্বই "
    "নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
).split()]

HI_0_99 = [_nfc(w) for w in (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरेपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()]

assert len(BN_0_99) == 100 and len(HI_0_99) == 100

LANG = {
    "bn": dict(
        words=BN_0_99, hundred=_nfc("শো"), thousand=_nfc("হাজার"), lakh=_nfc("লাখ"), crore=_nfc("কোটি"),
        point=_nfc("দশমিক"), percent=_nfc("শতাংশ"), joined_hundred=True,
        currency={"৳": _nfc("টাকা"), "₹": _nfc("রুপি"), "$": _nfc("ডলার"), "€": _nfc("ইউরো"), "£": _nfc("পাউন্ড")},
    ),
    "hi": dict(
        words=HI_0_99, hundred=_nfc("सौ"), thousand=_nfc("हज़ार"), lakh=_nfc("लाख"), crore=_nfc("करोड़"),
        point=_nfc("दशमलव"), percent=_nfc("प्रतिशत"), joined_hundred=False,
        currency={"₹": _nfc("रुपये"), "$": _nfc("डॉलर"), "€": _nfc("यूरो"), "£": _nfc("पाउंड"), "৳": _nfc("टका")},
    ),
}

# Bangla ordinals written with a digit and a suffix: ১ম, ২য়, ৩য়, ৪র্থ ...
BN_ORDINALS = {_nfc(k): _nfc(v) for k, v in {
    "১ম": "প্রথম", "২য়": "দ্বিতীয়", "৩য়": "তৃতীয়", "৪র্থ": "চতুর্থ", "৫ম": "পঞ্চম",
    "৬ষ্ঠ": "ষষ্ঠ", "৭ম": "সপ্তম", "৮ম": "অষ্টম", "৯ম": "নবম", "১০ম": "দশম",
}.items()}
BN_ORDINAL_RE = re.compile(
    "(?<![০-৯0-9])(" + "|".join(sorted(map(re.escape, BN_ORDINALS), key=len, reverse=True)) + r")(?![\wঀ-৿])")

DIGITS = "0-9০-৯०-९"
TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")
NUMBER_RE = re.compile(
    rf"(?:(?P<cur>[৳₹$€£])\s?)?"
    rf"(?<![{DIGITS}.,])(?P<int>[{DIGITS}]{{1,3}}(?:,[{DIGITS}]{{2,3}})+|[{DIGITS}]+)"
    rf"(?:\.(?P<frac>[{DIGITS}]+))?"
    rf"(?P<pct>\s?%)?"
)
HAS_DIGIT = re.compile(f"[{DIGITS}]")


def _below_100(n: int, t: dict) -> str:
    return t["words"][n]


def _hundreds(h: int, t: dict) -> str:
    # Bangla joins the word: একশো, দুইশো. Hindi keeps two words: एक सौ.
    return t["words"][h] + t["hundred"] if t["joined_hundred"] else f"{t['words'][h]} {t['hundred']}"


def say_int(n: int, lang: str) -> str:
    t = LANG[lang]
    if n < 100:
        return _below_100(n, t)
    if 1100 <= n <= 1999:  # read like a year: nineteen hundred seventy-one
        rest = n % 100
        head = _hundreds(n // 100, t)
        return f"{head} {_below_100(rest, t)}" if rest else head
    parts = []
    crore, n = divmod(n, 10_000_000)
    if crore:
        parts.append(f"{say_int(crore, lang)} {t['crore']}")
    lakh, n = divmod(n, 100_000)
    if lakh:
        parts.append(f"{_below_100(lakh, t)} {t['lakh']}")
    thousand, n = divmod(n, 1000)
    if thousand:
        parts.append(f"{_below_100(thousand, t)} {t['thousand']}")
    hundred, n = divmod(n, 100)
    if hundred:
        parts.append(_hundreds(hundred, t))
    if n:
        parts.append(_below_100(n, t))
    return " ".join(parts)


def _digit_by_digit(digits: str, lang: str) -> str:
    return " ".join(LANG[lang]["words"][int(d)] for d in digits)


def _say_match(m: re.Match, lang: str) -> str:
    t = LANG[lang]
    raw = m.group("int").translate(TO_ASCII)
    digits = raw.replace(",", "")
    if (len(digits) > 1 and digits[0] == "0") or len(digits) > 9:
        words = _digit_by_digit(digits, lang)  # phone numbers, codes, leading zeros
    else:
        words = say_int(int(digits), lang)
    if m.group("frac"):
        words += f" {t['point']} {_digit_by_digit(m.group('frac').translate(TO_ASCII), lang)}"
    if m.group("pct"):
        words += f" {t['percent']}"
    if m.group("cur"):
        words += f" {t['currency'][m.group('cur')]}"
    return words


def spell_numbers(text: str, lang: str) -> str:
    """Replace digits in Bangla or Hindi text with words. Other languages are returned unchanged."""
    if lang not in LANG or not HAS_DIGIT.search(text):
        return text
    if lang == "bn":
        text = BN_ORDINAL_RE.sub(lambda m: BN_ORDINALS[m.group(1)], text)
    return NUMBER_RE.sub(lambda m: _say_match(m, lang), text)
