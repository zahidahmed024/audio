import pytest

from app.lexicon import Lexicon, LexiconError


@pytest.fixture
def lex(tmp_path):
    return Lexicon(tmp_path / "lexicon.json")


def test_bangla_whole_word_only(lex):
    lex.set("রাম", "রা-ম", "bn")
    assert lex.apply("রাম বনে গেল।", "bn")[0] == "রা-ম বনে গেল।"
    # A vowel sign after the word means it is part of a longer word: no match.
    assert lex.apply("রামায়ণ পড়ো", "bn")[0] == "রামায়ণ পড়ো"
    assert lex.apply("রাম, সীতা", "bn")[0] == "রা-ম, সীতা"


def test_latin_ignores_case_and_longest_wins(lex):
    lex.set("AI", "এ আই", "any")
    lex.set("open AI", "ওপেন এ আই", "any")
    spoken, hits = lex.apply("Open AI makes ai tools. MAIL stays.", "en")
    assert spoken == "ওপেন এ আই makes এ আই tools. MAIL stays."
    assert {h.word for h in hits} == {"AI", "open AI"}


def test_replacement_is_not_rewritten(lex):
    lex.set("AI", "এ আই", "any")
    lex.set("আই", "WRONG", "any")
    assert lex.apply("AI", "bn")[0] == "এ আই"


def test_language_filter(lex):
    lex.set("डॉ.", "डॉक्टर", "hi")
    lex.set("Dr", "Doctor", "en")
    assert lex.apply("Dr Rao", "hi")[0] == "Dr Rao"
    assert lex.apply("Dr Rao", "en")[0] == "Doctor Rao"
    lex.set("Dr", "ডাক্তার", "bn")
    assert lex.apply("Dr Rao", "bn")[0] == "ডাক্তার Rao"


def test_language_entry_beats_any(lex):
    lex.set("Dr", "Doctor", "any")
    lex.set("Dr", "ডাক্তার", "bn")
    assert lex.apply("Dr", "bn")[0] == "ডাক্তার"
    assert lex.apply("Dr", "en")[0] == "Doctor"


def test_set_replaces_same_word_and_remove(lex):
    a = lex.set("AI", "এ আই", "bn")
    b = lex.set("ai", "এআই", "bn")
    assert a.id == b.id and len(lex.list()) == 1
    lex.remove(b.id)
    assert lex.list() == []
    with pytest.raises(LexiconError):
        lex.remove(b.id)


def test_rejects_tags_and_bad_language(lex):
    with pytest.raises(LexiconError, match="brackets"):
        lex.set("AI", "[whisper] এ আই")
    with pytest.raises(LexiconError):
        lex.set("AI", "এ আই", "fr")
    with pytest.raises(LexiconError):
        lex.set("  ", "x")
