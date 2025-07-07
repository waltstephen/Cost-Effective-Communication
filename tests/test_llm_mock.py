from dala.llm import MockBackend
from dala.llm.base import Message


def test_mock_determinism():
    a = MockBackend(seed=0)
    b = MockBackend(seed=0)
    msgs = [Message(role="user", content="Question: foo\nA. a\nB. b\nC. c\nD. d")]
    r1 = a.generate(msgs)
    r2 = b.generate(msgs)
    assert r1.text == r2.text


def test_mock_answers_mcq():
    m = MockBackend(seed=1)
    msgs = [Message(role="user", content="Q: 2+2?\nA. 3\nB. 4\nC. 5\nD. 6")]
    r = m.generate(msgs)
    assert "Answer:" in r.text


def test_mock_handles_code_prompt():
    m = MockBackend()
    msgs = [Message(role="user", content="```python\ndef f():\n    pass\n```")]
    r = m.generate(msgs)
    assert "```python" in r.text
