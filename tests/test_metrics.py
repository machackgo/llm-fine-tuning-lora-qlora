from lora_qlora.metrics import exact_match, f1_score, first_line, is_abstain, normalize


def test_normalize_drops_case_punctuation_articles():
    assert normalize("The  Common-Core!") == "common core"


def test_exact_match_takes_best_gold():
    assert exact_match("summa cum laude", ["cum laude", "Summa cum laude."]) == 100.0
    assert exact_match("cum laude", ["summa cum laude"]) == 0.0


def test_f1_partial_credit():
    # pred "cum laude" vs gold "summa cum laude": precision 1, recall 2/3 -> F1 0.8
    assert round(f1_score("cum laude", ["summa cum laude"]), 1) == 80.0
    assert f1_score("designs", ["designs into reality"]) == 50.0
    assert f1_score("nothing", ["designs"]) == 0.0


def test_first_line_strips_answer_prefix_and_markup():
    assert first_line('Answer: 1303\nbecause ...') == "1303"
    assert first_line("**Spanish moss**") == "Spanish moss"


def test_abstain_detection():
    assert is_abstain("NOT IN CONTEXT")
    assert is_abstain("The passage does not mention it.")
    assert not is_abstain("Robert A. Millikan")
