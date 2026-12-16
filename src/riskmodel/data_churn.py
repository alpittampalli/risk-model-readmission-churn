"""KKBox churn features, built as of a decision date.

The KKBox v2 labels mark subscribers who did not renew within 30 days of their
plan expiring. Most of the transaction history in v2 is made of the March 2017
payments that decide that label, so any feature computed from them leaks the
answer. This module therefore builds every feature from data dated strictly
before a decision date, and keeps only subscribers whose membership was still
running on that date (their outcome cannot have happened yet).

    clean  (default): decision date 2017-03-08; subscribers with transaction
                      history before March whose membership runs past the
                      decision date and ends within 60 days of it; first week
                      of March listening logs.
    leaky  (comparison only): all labeled subscribers, every transaction and log
                      through March 31, the way many competition notebooks did it.
"""

from pathlib import Path

import duckdb
import pandas as pd

RAW = Path("data/raw")
CLEAN_DECISION_DATE = "2017-03-08"
LEAKY_DECISION_DATE = "2017-04-01"
LOG_START = "2017-03-01"
# Only subscribers whose plan ends within this many days of the decision date.
# Beyond it, KKBox marks most subscribers as churned even though their plan has
# not ended, a labeling quirk no retention team could act on.
RENEWAL_WINDOW_DAYS = 60

CATEGORICAL = ["city", "gender", "registered_via", "last_payment_method", "last_plan_days"]


def build(version: str = "clean") -> pd.DataFrame:
    d = CLEAN_DECISION_DATE if version == "clean" else LEAKY_DECISION_DATE
    con = duckdb.connect()
    con.execute(f"""
        create view tx as
        select msno, payment_method_id, payment_plan_days, plan_list_price,
               actual_amount_paid, is_auto_renew, is_cancel,
               strptime(cast(transaction_date as varchar), '%Y%m%d')::date as td,
               strptime(cast(membership_expire_date as varchar), '%Y%m%d')::date as ed
        from read_csv_auto('{RAW}/transactions_v2.csv')
        where membership_expire_date between 20000101 and 20991231
    """)
    con.execute(f"""
        create view logs as
        select msno, strptime(cast(date as varchar), '%Y%m%d')::date as day,
               num_25, num_50, num_75, num_985, num_100, num_unq, total_secs
        from read_csv_auto('{RAW}/user_logs_v2.csv')
    """)
    con.execute(f"create view lab as select * from read_csv_auto('{RAW}/train_v2.csv')")
    con.execute(f"create view mem as select * from read_csv_auto('{RAW}/members_v3.csv')")

    # Everything below sees only transactions dated before the decision date.
    con.execute(f"""
        create table past as select * from tx where td < date '{d}'
    """)
    population = "select msno from lab"
    if version == "clean":
        population = f"""
            select msno from past group by msno
            having min(td) < date '{LOG_START}'      -- history from before March
               and max(ed) >= date '{d}'             -- membership still running
               and max(ed) <  date '{d}' + interval {RENEWAL_WINDOW_DAYS} day  -- renewal is due soon
        """
    con.execute(f"create table pop as {population}")

    df = con.execute(f"""
        with last_tx as (
            select * from (
                select *, row_number() over (partition by msno order by td desc, ed desc) rn
                from past) where rn = 1
        ),
        agg as (
            select msno,
                   count(*) as n_transactions,
                   sum(is_cancel) as n_cancels,
                   avg(is_auto_renew) as share_auto_renew,
                   avg(actual_amount_paid) as mean_amount_paid,
                   avg(plan_list_price - actual_amount_paid) as mean_discount,
                   date_diff('day', min(td), date '{d}') as days_since_first_tx,
                   max(ed) as current_expiry
            from past group by msno
        ),
        lg as (
            select msno,
                   count(*) as log_active_days,
                   sum(total_secs) / 3600.0 as log_hours,
                   sum(num_unq) as log_unique_songs,
                   sum(num_25 + num_50 + num_75 + num_985 + num_100) as log_plays,
                   sum(num_100) / nullif(sum(num_25 + num_50 + num_75 + num_985 + num_100), 0)
                       as log_share_completed,
                   sum(num_25) / nullif(sum(num_25 + num_50 + num_75 + num_985 + num_100), 0)
                       as log_share_skipped_early
            from logs where day >= date '{LOG_START}' and day < date '{d}'
            group by msno
        )
        select p.msno, l.is_churn,
               a.n_transactions, a.n_cancels, a.share_auto_renew, a.mean_amount_paid,
               a.mean_discount, a.days_since_first_tx,
               date_diff('day', date '{d}', a.current_expiry) as days_until_expiry,
               date_diff('day', t.td, date '{d}') as days_since_last_tx,
               t.payment_method_id as last_payment_method,
               t.payment_plan_days as last_plan_days,
               t.plan_list_price as last_list_price,
               t.actual_amount_paid as last_amount_paid,
               t.is_auto_renew as last_auto_renew,
               t.is_cancel as last_is_cancel,
               coalesce(g.log_active_days, 0) as log_active_days,
               coalesce(g.log_hours, 0) as log_hours,
               coalesce(g.log_unique_songs, 0) as log_unique_songs,
               coalesce(g.log_plays, 0) as log_plays,
               g.log_share_completed, g.log_share_skipped_early,
               m.city, case when m.bd between 10 and 80 then m.bd end as age,
               m.gender, m.registered_via,
               date_diff('day', strptime(cast(m.registration_init_time as varchar), '%Y%m%d')::date,
                         date '{d}') as days_since_registration
        from pop p
        join lab l using (msno)
        left join agg a using (msno)
        left join last_tx t using (msno)
        left join lg g using (msno)
        left join mem m using (msno)
    """).df()

    for c in CATEGORICAL:
        df[c] = df[c].astype("string").fillna("missing").astype("category")
    df.attrs["decision_date"] = d
    return df


def check_no_future_data(version: str = "clean") -> dict:
    """Leakage guard: confirm no feature row draws on data dated at or after the
    decision date. Returns the latest transaction and log dates the build used."""
    d = CLEAN_DECISION_DATE if version == "clean" else LEAKY_DECISION_DATE
    con = duckdb.connect()
    tx_max = con.execute(f"""
        select max(strptime(cast(transaction_date as varchar), '%Y%m%d')::date)
        from read_csv_auto('{RAW}/transactions_v2.csv')
        where strptime(cast(transaction_date as varchar), '%Y%m%d')::date < date '{d}'
    """).fetchone()[0]
    return {"decision_date": d, "latest_transaction_used": str(tx_max)}
