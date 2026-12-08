"""
Serve tools and resources of the MCP
"""

from mcp.server import MCPServer

mcp = MCPServer()


@mcp.tool()
def my_mcp_tool_1():
    return {
        'my_mcp_tool_param': 'my_mcp_tool_value',
    }


@mcp.tool()
def my_mcp_tool_2():
    pass


@mcp.resource('restaurant://first')
def my_mcp_resource_1():
    pass


@mcp.resource('restaurant://second')
def my_mcp_resource_2():
    pass


if __name__ == '__main__':
    mcp.run(
        transport='streamable-http',
        host='0.0.0.0',
        port=8000,
        stateless_http=True,
        json_response=True,
    )