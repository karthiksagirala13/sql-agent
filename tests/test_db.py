import pytest

from sql_agent.db import Database, SQLError


@pytest.fixture(scope="module")
def db():
    return Database()


def test_count_matches_known_table(db):
    res = db.run_sql("SELECT COUNT(*) FROM Track")
    assert res.rows == [[3503]]
    assert res.columns


def test_with_cte_allowed(db):
    res = db.run_sql("WITH t AS (SELECT GenreId FROM Genre) SELECT COUNT(*) FROM t")
    assert res.rows[0][0] == 25


def test_leading_comment_allowed(db):
    assert db.run_sql("-- count\nSELECT COUNT(*) FROM Artist").rows == [[275]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM Track",
        "DROP TABLE Track",
        "INSERT INTO Genre (Name) VALUES ('x')",
        "UPDATE Track SET Name = 'x'",
        "PRAGMA table_info(Track)",
        "ATTACH DATABASE 'x.db' AS x",
        "CREATE TABLE t (a int)",
        "",
        "   ",
    ],
)
def test_writes_and_other_statements_rejected(db, sql):
    with pytest.raises(SQLError):
        db.run_sql(sql)


def test_multiple_statements_rejected(db):
    with pytest.raises(SQLError):
        db.run_sql("SELECT 1; DROP TABLE Track")


def test_data_unchanged_after_rejected_writes(db):
    with pytest.raises(SQLError):
        db.run_sql("DELETE FROM Track")
    assert db.run_sql("SELECT COUNT(*) FROM Track").rows == [[3503]]


def test_row_cap_and_truncation_flag(db):
    res = db.run_sql("SELECT * FROM Track", max_rows=10)
    assert res.row_count == 10 and res.truncated


def test_bad_sql_gives_sqlerror_not_crash(db):
    with pytest.raises(SQLError) as e:
        db.run_sql("SELECT nope FROM Track")
    assert "no such column" in str(e.value).lower()


def test_runaway_query_is_stopped(db):
    sql = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 100000000) "
        "SELECT COUNT(*) FROM c"
    )
    with pytest.raises(SQLError) as e:
        db.run_sql(sql, timeout_s=0.5)
    assert "time limit" in str(e.value).lower()


def test_describe_table_is_case_insensitive_and_has_sample(db):
    d = db.describe_table("invoice")
    assert d["table"] == "Invoice"
    assert any(c["name"] == "Total" for c in d["columns"])
    assert len(d["sample_rows"]) == 3


def test_describe_unknown_table(db):
    with pytest.raises(SQLError):
        db.describe_table("Nope")


def test_list_tables_has_11_tables(db):
    names = {t["table"] for t in db.list_tables()}
    assert len(names) == 11 and {"Track", "Invoice", "Customer"} <= names
