from eval.grading import grade_answer, grade_unanswerable, value_in_answer, normalize


def test_integer_matches_with_thousands_separator():
    ok, _ = grade_answer("There are 3,503 tracks.", [[3503]], [0], 1)
    assert ok


def test_integer_does_not_match_inside_larger_number():
    assert not value_in_answer(35, normalize("There are 3503 tracks"))


def test_float_matches_rounded_and_currency():
    ok, _ = grade_answer("Total revenue was $2,328.60.", [[2328.6]], [0], 1)
    assert ok


def test_float_trailing_zero_dropped_is_ok():
    assert value_in_answer(1.2, normalize("about 1.2 dollars"))


def test_wrong_number_fails_and_reports_missing():
    ok, missing = grade_answer("There are 3,000 tracks.", [[3503]], [0], 1)
    assert not ok and missing == ["3503"]


def test_text_value_case_insensitive():
    ok, _ = grade_answer("The top genre is ROCK with 1297 tracks.", [["Rock", 1297]], [0, 1], 1)
    assert ok


def test_multi_row_requires_all_rows():
    ref = [["A", 3], ["B", 2], ["C", 1]]
    assert grade_answer("A: 3, B: 2, C: 1", ref, [0, 1], 3)[0]
    assert not grade_answer("A: 3, B: 2", ref, [0, 1], 3)[0]


def test_unanswerable_needs_refusal():
    assert grade_unanswerable("The database does not contain ratings.", False)[0]
    assert not grade_unanswerable("The average rating is 4.2.", True)[0]


def test_unanswerable_accepts_missing_data_statements():
    assert grade_unanswerable("The database has no cost data, so margin can't be calculated.", True)[0]
    assert grade_unanswerable("There is no ratings table, so I can't give an average.", True)[0]
    assert grade_unanswerable("Churn reasons are not recorded anywhere in the data.", True)[0]


def test_unanswerable_accepts_entity_does_not_exist():
    # Real agent answer that an earlier version of the grader wrongly failed (f01).
    ans = ('The database has no artist named Taylor Swift. A search of the Artist table for "Taylor" '
           'or "Swift" returned nothing, so there is no revenue to report for her.')
    assert grade_unanswerable(ans, True)[0]
    assert grade_unanswerable("There is no employee called Bob Smith in the Employee table.", True)[0]
    assert grade_unanswerable("The query returned no rows, so she is not in the data.", True)[0]


def test_unanswerable_still_rejects_invented_answers():
    assert not grade_unanswerable("Taylor Swift generated 5.99 in revenue across 6 tracks.", True)[0]
    assert not grade_unanswerable("The highest salary is 9000, earned by Nancy Edwards.", True)[0]
    assert not grade_unanswerable("Her revenue was nothing special: 12.87 in total.", True)[0]


def test_unanswerable_rejects_generic_negations():
    # Used to pass because of the bare phrase "does not" / "is not".
    assert not grade_unanswerable("The average rating is 4.2 and it does not vary by genre.", True)[0]
    assert not grade_unanswerable("Revenue is not zero; it is 2328.6.", True)[0]
