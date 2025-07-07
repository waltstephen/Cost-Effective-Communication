from dala.prompts import SYSTEM_PROMPTS, get_prompt


def test_known_specialty_returns_specific_prompt():
    assert get_prompt("math") == SYSTEM_PROMPTS["math"]
    assert get_prompt("code") == SYSTEM_PROMPTS["code"]


def test_unknown_specialty_falls_back_to_generalist():
    p = get_prompt("totally-made-up-role")
    assert "generalist" in p.lower()


def test_custom_default_is_honoured():
    assert get_prompt("unknown-role", default="hello") == "hello"


def test_all_specialties_have_non_empty_prompts():
    for k, v in SYSTEM_PROMPTS.items():
        assert isinstance(v, str) and v.strip(), k
