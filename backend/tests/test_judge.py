from eval.judge import parse_judgement


def test_parse_judgement_extracts_json():
    j = parse_judgement('Sure: {"faithfulness": 4, "relevance": 5, "unsupported_claims": ["won an Oscar"]}')
    assert j == {"faithfulness": 4, "relevance": 5, "unsupported_claims": ["won an Oscar"]}


def test_parse_judgement_rejects_bad_output():
    assert parse_judgement("no json here") is None
    assert parse_judgement('{"faithfulness": 9, "relevance": 1}') is None
