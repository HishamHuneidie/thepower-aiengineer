"""
MCP server of the Restaurante Olivo: serves the tools the agent uses for live data
(reservations and opening status). Static knowledge (menu, allergens...) lives in the RAG.
"""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from mcp.server import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp_server.application import use_cases

TIMEZONE = ZoneInfo('Europe/Madrid')

mcp = MCPServer('restaurante-olivo')


# Invalid input comes back as {'error': ...} instead of an exception: the MCP SDK hides exception
# messages ("Error executing tool"), and the agent needs the reason to explain it to the user.


@mcp.tool()
def get_reservation(code: str) -> dict:
    """Looks up a reservation by its 4-digit code. Returns found=False if the code does not exist."""
    try:
        return use_cases.get_reservation(code)
    except ValueError as error:
        return {'error': str(error)}


@mcp.tool()
def get_opening_status(day: str | None = None) -> dict:
    """Opening status of the restaurant for a date (YYYY-MM-DD, Madrid time; today if omitted):
    services with their hours, closing reason if closed, and, for today, whether it is open right now."""
    now = datetime.now(TIMEZONE)
    try:
        target = date.fromisoformat(day) if day else now.date()
    except ValueError:
        return {'error': 'La fecha debe tener el formato AAAA-MM-DD, por ejemplo 2027-01-09.'}

    return use_cases.get_opening_status(target, now)


@mcp.resource('restaurant://info')
def restaurant_info() -> dict:
    """Basic contact data of the restaurant"""
    return {
        'name': 'Restaurante Olivo',
        'address': 'Calle del Mar 24, Valencia',
        'phone': '961 234 567',
        'phone_hours': 'martes a domingo, 11:00-23:30',
    }


@mcp.custom_route('/health', methods=['GET'], include_in_schema=False)
async def health(request: Request) -> JSONResponse:
    """Liveness check for docker-compose and the cloud. Lists the loaded tools: a server running
    old code (e.g. without get_reservation) shows it here, before the agent hits "Unknown tool"."""
    tools = sorted(tool.name for tool in await mcp.list_tools())
    return JSONResponse({'status': 'ok', 'server': mcp.name, 'tools': tools})


if __name__ == '__main__':
    mcp.run(
        transport='streamable-http',
        host='0.0.0.0',
        port=8000,
        stateless_http=True,
        json_response=True,
    )
