"""
Utils for connection to ddbb.

A pool instead of a single connection: if Supabase drops a connection (idle time-out, restart, network
blip), the pool checks each connection before lending it and replaces the broken ones. With one
connection, every request after a drop would fail until the app is restarted.
"""

import os

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

DATABASE_URL = os.getenv('DATABASE_URL')
DB_POOL_MAX_SIZE = int(os.getenv('DB_POOL_MAX_SIZE', '5'))
DB_POOL_TIMEOUT = float(os.getenv('DB_POOL_TIMEOUT', '10'))  # seconds to wait for a free connection

pool = None
checkpointer = None


def get_pool() -> ConnectionPool:
    """Generate DDBB connection pool (once)"""
    global pool

    if pool is not None:
        return pool

    pool = ConnectionPool(
        DATABASE_URL,
        min_size=1,
        max_size=DB_POOL_MAX_SIZE,
        timeout=DB_POOL_TIMEOUT,
        # Settings PostgresSaver needs on every connection
        kwargs={'autocommit': True, 'prepare_threshold': 0, 'row_factory': dict_row},
        configure=register_vector,  # lets psycopg send numpy vectors as pgvector values (RAG search)
        check=ConnectionPool.check_connection,  # replaces connections Supabase has dropped
        open=True,
    )

    return pool


def get_checkpointer():
    """Create checkpointer"""
    global checkpointer

    if checkpointer is not None:
        return checkpointer

    checkpointer = PostgresSaver(get_pool())
    checkpointer.setup()

    return checkpointer
