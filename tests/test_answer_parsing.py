from dala.utils.answer_parsing import (
    extract_code_block,
    parse_mcq_answer,
    parse_numeric_answer,
)


def test_parse_mcq_answer_variants():
    assert parse_mcq_answer("Answer: C") == "C"
    assert parse_mcq_answer("The final answer is B because ...") == "B"
    assert parse_mcq_answer("D. because ...") == "D"
    assert parse_mcq_answer("absolutely nothing here") is None


def test_parse_numeric_answer_variants():
    assert parse_numeric_answer("The answer is 42") == "42"
    assert parse_numeric_answer("compute...\n#### 7") == "7"
    assert parse_numeric_answer("2+2 = 4\n") == "4"
    assert parse_numeric_answer("... 1, 2, 3 ...") == "3"


def test_parse_numeric_answer_strips_trailing_period():
    # Regression: the ".\n" at end of a sentence used to leak into the match.
    assert parse_numeric_answer("the answer is 42.") == "42"
    assert parse_numeric_answer("So it's 3.14.") == "3.14"


def test_extract_code_block():
    text = "here is code\n```python\ndef f():\n    return 1\n```\nend"
    assert "def f" in extract_code_block(text)
    assert extract_code_block("no block") == "no block"
