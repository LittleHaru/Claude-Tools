"""
The project's tools, served over MCP (Model Context Protocol) as the 'weather' server.

Any MCP client - Claude Code, Claude Desktop, etc. - can discover and call them.
Tool logic and descriptions are imported from weather_agent.py and air_quality.py,
so the API script and this server share one source of truth.

Run by an MCP client (configured in .mcp.json), not by hand. To poke at it
manually:  mcp dev weather_mcp_server.py   (opens the MCP Inspector)
"""

from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

import air_quality
import common
import weather_agent

server = MCPServer("weather")


@server.tool(
    name="get_weather",
    description=weather_agent.WEATHER_TOOL["description"],
    # Hints the client can use for permissions/UX: this tool only reads data
    # and reaches out to an external service.
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
def get_weather(
    location: Annotated[str, Field(description=(
        "City name, optionally with country or region, "
        "e.g. 'Seattle' or 'Sydney, Australia'."
    ))],
    units: Annotated[Literal["celsius", "fahrenheit"], Field(description=(
        "Temperature units. Default 'celsius'; use 'fahrenheit' for US users or if asked."
    ))] = "celsius",
) -> dict:
    try:
        return weather_agent.get_weather(location, units)
    except weather_agent.ToolError as e:
        # MCP's ToolError = "a failure you anticipated": its message reaches the
        # model (isError=true). Any OTHER exception is treated as a crash and the
        # model only sees a generic "Error executing tool" - so convert ours.
        raise ToolError(str(e)) from e


@server.tool(
    name="get_forecast",
    description=weather_agent.FORECAST_TOOL["description"],
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
def get_forecast(
    location: Annotated[str, Field(description=(
        "City name, optionally with country or region, e.g. 'Penang' or 'Kyoto, Japan'."
    ))],
    days: Annotated[int, Field(description=(
        "How many days to return, starting tomorrow, from 1 to 14. "
        "Use 1 for 'tomorrow'; use enough days to reach the latest date the user mentions."
    ))],
    units: Annotated[Literal["celsius", "fahrenheit"], Field(description=(
        "Temperature units. Default 'celsius'; use 'fahrenheit' for US users or if asked."
    ))] = "celsius",
) -> dict:
    try:
        return weather_agent.get_forecast(location, days, units)
    except weather_agent.ToolError as e:
        raise ToolError(str(e)) from e


# Parameter descriptions are read from the tool definition rather than retyped,
# so the API version and the MCP version can't drift apart.
_AQ_PARAMS = air_quality.AIR_QUALITY_TOOL["input_schema"]["properties"]


@server.tool(
    name="get_air_quality",
    description=air_quality.AIR_QUALITY_TOOL["description"],
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
)
def get_air_quality(
    location: Annotated[str, Field(description=_AQ_PARAMS["location"]["description"])],
    detail: Annotated[
        Literal["summary", "full"], Field(description=_AQ_PARAMS["detail"]["description"])
    ] = "summary",
) -> dict:
    try:
        return air_quality.get_air_quality(location, detail)
    except common.ToolError as e:
        raise ToolError(str(e)) from e


if __name__ == "__main__":
    server.run()  # stdio transport: the client launches this process and talks over stdin/stdout
