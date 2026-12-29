"""
MCP client: calls the tools of the restaurant's MCP server
"""

import asyncio
import json
import os

from dotenv import load_dotenv
from mcp import Client

from app.infrastructure.observability import traced

load_dotenv()

MCP_URL = os.getenv('MCP_URL')
MCP_TIMEOUT = float(os.getenv('MCP_TIMEOUT', '10'))  # seconds


class MCPUnavailableError(Exception):
    """The MCP server could not be reached, failed, or did not answer in time"""


async def _call_tool(name: str, arguments: dict) -> dict:
    async with Client(MCP_URL) as client:
        result = await client.call_tool(name, arguments)

    if result.is_error:
        raise MCPUnavailableError(f'MCP tool "{name}" failed: {result.content[0].text if result.content else ""}')

    return json.loads(result.content[0].text)


@traced('mcp-call')
def call_tool(name: str, arguments: dict) -> dict:
    """Sync wrapper: the graph runs sync, the MCP client is async.
    Any connection problem or time-out becomes MCPUnavailableError."""
    try:
        return asyncio.run(asyncio.wait_for(_call_tool(name, arguments), MCP_TIMEOUT))
    except MCPUnavailableError:
        raise
    except Exception as error:
        raise MCPUnavailableError(f'MCP server not available at {MCP_URL}: {error!r}') from error
