"""
Utils for connection to ddbb
"""

import os

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import dict_row

load_dotenv()

DATABASE_URL = os.getenv('DATABASE_URL')

conn = None
checkpointer = None

def connect():
    """Generate DDBB connection"""
    global conn

    if conn is not None:
        return conn

    conn = Connection.connect(
        DATABASE_URL,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )

    return conn


def get_checkpointer():
    """Create checkpointer"""
    global checkpointer

    if checkpointer is not None:
        return checkpointer

    checkpointer = PostgresSaver(connect())
    checkpointer.setup()

    return checkpointer





