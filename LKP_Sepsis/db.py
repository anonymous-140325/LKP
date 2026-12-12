"""Connection helper for the local mimiciv Postgres database.

Auth comes from %APPDATA%\\postgresql\\pgpass.conf, same as psql -
no password is stored here.
"""
from sqlalchemy import create_engine

DB_URL = "postgresql+psycopg2://postgres@localhost:5432/mimiciv"


def get_engine():
    return create_engine(DB_URL)
