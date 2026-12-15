import unicodedata

import pytest

from app.numbers import BN_0_99, HI_0_99, say_int, spell_numbers


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@pytest.mark.parametrize("text, expected", [
    ("ট্রেনটি ১০টা ৩০ মিনিটে ছাড়বে।", "ট্রেনটি দশটা ত্রিশ মিনিটে ছাড়বে।"),
    ("১৯৭১ সালে", "উনিশশো একাত্তর সালে"),
    ("২০২৪ সালে", "দুই হাজার চব্বিশ সালে"),
    ("১,২৫,০০০ টাকা", "এক লাখ পঁচিশ হাজার টাকা"),
    ("৩.৫ কেজি", "তিন দশমিক পাঁচ কেজি"),
    ("৫০% ছাড়", "পঞ্চাশ শতাংশ ছাড়"),
    ("সে ২য় হয়েছে", "সে দ্বিতীয় হয়েছে"),
    ("দাম ৳৫০০", "দাম পাঁচশো টাকা"),
    ("আমার বয়স 25", "আমার বয়স পঁচিশ"),
    ("নম্বর ০১৭১২", "নম্বর শূন্য এক সাত এক দুই"),
    ("১০৫ জন", "একশো পাঁচ জন"),
    ("কোনো সংখ্যা নেই।", "কোনো সংখ্যা নেই।"),
])
def test_bangla(text, expected):
    assert spell_numbers(nfc(text), "bn") == nfc(expected)


@pytest.mark.parametrize("text, expected", [
    ("1971 में", "उन्नीस सौ इकहत्तर में"),
    ("25 लोग", "पच्चीस लोग"),
    ("१०५ रुपये", "एक सौ पाँच रुपये"),
    ("₹500 दो", "पाँच सौ रुपये दो"),
    ("2,50,000", "दो लाख पचास हज़ार"),
])
def test_hindi(text, expected):
    assert spell_numbers(nfc(text), "hi") == nfc(expected)


def test_english_unchanged():
    assert spell_numbers("I have 3 cats", "en") == "I have 3 cats"


def test_tables_complete_and_large_numbers():
    assert len(set(BN_0_99)) == 100 and len(set(HI_0_99)) == 100
    assert say_int(3_45_00_000, "bn") == nfc("তিন কোটি পঁয়তাল্লিশ লাখ")
    assert say_int(1000, "hi") == nfc("एक हज़ार")
