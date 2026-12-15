from app.emotions import match_emotion
from app.langdetect import detect_language
from app.script_parser import parse


def speech(segments):
    return [s for s in segments if s.kind == "speech"]


def test_suffix_tag_user_example():
    segs = speech(parse("now i am mad at you -( angry / diferent types of moods )"))
    assert len(segs) == 1
    assert segs[0].text == "now i am mad at you"
    assert segs[0].emotion == "angry"
    assert segs[0].lang == "en"


def test_suffix_tag_after_full_stop_attaches_to_previous_sentence():
    segs = speech(parse("I am fine. now i am mad at you. (angry) Okay then."))
    assert [s.emotion for s in segs] == ["neutral", "angry", "neutral"]
    assert segs[1].text == "now i am mad at you."


def test_prefix_whisper_bangla_two_sentences():
    segs = speech(parse("[whisper] একদিন এক রাজা ছিল। সে খুব একা ছিল।"))
    assert len(segs) == 2
    assert all(s.lang == "bn" and s.emotion == "whisper" for s in segs)
    assert segs[0].text == "একদিন এক রাজা ছিল।"


def test_hindi_suffix_alias():
    segs = speech(parse("मैं तुमसे नाराज़ हूँ (गुस्सा)"))
    assert segs[0].lang == "hi"
    assert segs[0].emotion == "angry"
    assert segs[0].text == "मैं तुमसे नाराज़ हूँ"


def test_bangla_suffix_alias():
    segs = speech(parse("আমি তোমার উপর রেগে আছি (রাগ)।"))
    assert segs[0].emotion == "angry"
    assert segs[0].lang == "bn"


def test_ordinary_parentheses_stay_text():
    segs = speech(parse("see the map (page 2) now."))
    assert len(segs) == 1
    assert segs[0].text == "see the map (page 2) now."
    assert segs[0].emotion == "neutral"
    segs = speech(parse("He told me (he was sad) yesterday."))
    assert segs[0].text == "He told me (he was sad) yesterday."


def test_suffix_overrides_prefix_only_for_one_sentence():
    segs = speech(parse("[whisper] Come closer. I am angry now (angry). Listen carefully."))
    assert [s.emotion for s in segs] == ["whisper", "angry", "whisper"]
    assert [s.emotion_source for s in segs] == ["prefix", "suffix", "prefix"]


def test_reset_tags():
    segs = speech(parse("[sad] One. [/sad] Two. [happy] Three. [normal] Four."))
    assert [s.emotion for s in segs] == ["sad", "neutral", "happy", "neutral"]


def test_pause_tag():
    segs = parse("Hello. [pause=1.5] World. [pause 500ms] End. [pause]")
    pauses = [s.pause_after for s in segs if s.kind == "pause"]
    assert pauses == [1.5, 0.5, 0.5]


def test_language_override():
    segs = speech(parse("[en] namaste dosto. [auto] नमस्ते दोस्तों।"))
    assert segs[0].lang == "en" and segs[0].lang_forced
    assert segs[1].lang == "hi" and not segs[1].lang_forced
    segs = speech(parse("[hi] namaste. [/hi] hello."))
    assert [s.lang for s in segs] == ["hi", "en"]


def test_mixed_story_paragraphs_and_pauses():
    text = (
        "[narration] Once upon a time there was a king.\n\n"
        "[whisper] রাজা খুব একা ছিল। (sad)\n"
        "राजा ने कहा, मुझे अकेला छोड़ दो! (गुस्सा)"
    )
    segs = speech(parse(text))
    assert [(s.lang, s.emotion) for s in segs] == [("en", "narration"), ("bn", "sad"), ("hi", "angry")]
    assert segs[0].pause_after == 0.6  # paragraph break
    assert segs[1].pause_after == 0.25
    assert segs[-1].pause_after == 0.0


def test_unknown_square_brackets_stay_text():
    segs = speech(parse("Read chapter [3] first."))
    assert segs[0].text == "Read chapter [3] first."


def test_match_emotion_variants():
    assert match_emotion("in an angry voice") == "angry"
    assert match_emotion("very sad") == "sad"
    assert match_emotion("whispering, slowly") == "whisper"
    assert match_emotion("ফিসফিস করে") == "whisper"
    assert match_emotion("फुसफुसाते हुए") == "whisper"
    assert match_emotion("page 2") is None
    assert match_emotion("he was sad") is None


def test_detect_language():
    assert detect_language("আমি ভালো আছি।") == "bn"
    assert detect_language("मैं ठीक हूँ।") == "hi"
    assert detect_language("I am fine.") == "en"
    assert detect_language("123", default="bn") == "bn"
    assert detect_language("আমি OK আছি") == "bn"
