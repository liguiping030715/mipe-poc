
import os

import psycopg


def connect_postgres():

    password = os.getenv("MIPE_PG_PASSWORD")

    if not password:
        raise RuntimeError(
            "Missing MIPE_PG_PASSWORD"
        )

    return psycopg.connect(
        host="127.0.0.1",
        port=int(
            os.getenv("MIPE_PG_PORT", "5432")
        ),
        dbname="mipe_knowledge",
        user="mipe_app",
        password=password,
        connect_timeout=10
    )
