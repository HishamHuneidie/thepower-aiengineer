"""
MCP client. It connects to MCP server
"""

import json
import os

from mcp import Client

MCP_URL = os.getenv("MCP_URL")


async def mcp_call_1():
    async with Client(MCP_URL) as cli:
        result = await cli.call_tool('my_mcp_tool_1', {})
        return json.loads(result.content[0].text)





