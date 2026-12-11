"""Validate the eval set itself: every reference query runs and returns what it should."""
import json
from pathlib import Path

import pytest

from sql_agent.db import Database

QUESTIONS = json.loads((Path(__file__).resolve().parent.parent / "eval" / "questions.json").read_text(encoding="utf-8"))
ANSWERABLE = [q for q in QUESTIONS if not q.get("unanswerable")]


HARD = json.loads((Path(__file__).resolve().parent.parent / "eval" / "questions_hard.json").read_text(encoding="utf-8"))
HARD_ANSWERABLE = [q for q in HARD if not q.get("unanswerable")]


def test_ids_unique_and_count():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids)) == 31


def test_hard_ids_unique_and_count():
    ids = [q["id"] for q in HARD]
    assert len(ids) == len(set(ids)) == 22
    assert not set(ids) & {q["id"] for q in QUESTIONS}


@pytest.mark.parametrize("q", HARD_ANSWERABLE, ids=[q["id"] for q in HARD_ANSWERABLE])
def test_hard_reference_sql_runs_and_shape_matches(q):
    res = Database().run_sql(q["reference_sql"], max_rows=50)
    assert res.row_count == q["rows"], f'{q["id"]}: expected {q["rows"]} rows, got {res.row_count}'
    assert max(q["key_cols"]) < len(res.columns)
    flat = [v for row in res.rows for v in row]
    assert all(v is not None for v in flat), "reference returned NULL"
    assert all(v != 0 for v in flat), "zero answers are hard to grade by matching"


@pytest.mark.parametrize("q", ANSWERABLE, ids=[q["id"] for q in ANSWERABLE])
def test_reference_sql_runs_and_shape_matches(q):
    res = Database().run_sql(q["reference_sql"], max_rows=50)
    assert res.row_count >= q["rows"], q["id"]
    assert max(q["key_cols"]) < len(res.columns)
    assert all(v is not None for row in res.rows[: q["rows"]] for v in row), "reference returned NULL"
    assert all(v != 0 for row in res.rows[: q["rows"]] for v in row), "zero answers are hard to grade by matching"


def test_no_ties_at_the_cutoff_for_top_n_questions():
    """A top-N reference must not hide a tie at the boundary, or the answer would be ambiguous."""
    db = Database()
    checks = {
        "q11": "SELECT Country, COUNT(*) n FROM Customer GROUP BY Country ORDER BY n DESC LIMIT 2",
        "q12": "SELECT g.Name, COUNT(*) n FROM Track t JOIN Genre g ON g.GenreId=t.GenreId GROUP BY g.GenreId ORDER BY n DESC LIMIT 2",
        "q13": "SELECT ar.Name, COUNT(*) n FROM Album a JOIN Artist ar ON ar.ArtistId=a.ArtistId GROUP BY ar.ArtistId ORDER BY n DESC LIMIT 2",
        "q20": "SELECT a.Title, COUNT(*) n FROM Track t JOIN Album a ON a.AlbumId=t.AlbumId GROUP BY a.AlbumId ORDER BY n DESC LIMIT 2",
        "q14": "SELECT e.LastName, COUNT(*) n FROM Customer c JOIN Employee e ON e.EmployeeId=c.SupportRepId GROUP BY e.EmployeeId ORDER BY n DESC LIMIT 2",
        "q15": "SELECT m.Name, COUNT(*) n FROM Track t JOIN MediaType m ON m.MediaTypeId=t.MediaTypeId GROUP BY m.MediaTypeId ORDER BY n DESC LIMIT 2",
        "q17": "SELECT g.Name, ROUND(SUM(il.UnitPrice*il.Quantity),2) r FROM InvoiceLine il JOIN Track t ON t.TrackId=il.TrackId JOIN Genre g ON g.GenreId=t.GenreId GROUP BY g.GenreId ORDER BY r DESC LIMIT 2",
        "q18": "SELECT c.LastName, ROUND(SUM(i.Total),2) s FROM Invoice i JOIN Customer c ON c.CustomerId=i.CustomerId GROUP BY c.CustomerId ORDER BY s DESC LIMIT 2",
        "q19": "SELECT BillingCountry, ROUND(SUM(Total),2) s FROM Invoice GROUP BY BillingCountry ORDER BY s DESC LIMIT 2",
        "q22": "SELECT strftime('%Y', InvoiceDate) y, ROUND(SUM(Total),2) s FROM Invoice GROUP BY y ORDER BY s DESC LIMIT 2",
        "q09": "SELECT Name, Milliseconds FROM Track ORDER BY Milliseconds DESC LIMIT 2",
    }
    ties = []
    for qid, sql in checks.items():
        rows = db.run_sql(sql).rows
        if rows[0][1] == rows[1][1]:
            ties.append(qid)
    assert not ties, f"tie for first place in {ties}; reword or fix the question"
