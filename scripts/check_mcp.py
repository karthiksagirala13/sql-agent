"""Connect to the MCP server over stdio as a real client and call each tool."""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "sql_agent.mcp_server"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", sorted(t.name for t in tools.tools))
            r1 = await s.call_tool("run_sql", {"query": "SELECT COUNT(*) FROM Track"})
            print("run_sql ->", r1.content[0].text)
            r2 = await s.call_tool("run_sql", {"query": "DROP TABLE Track"})
            print("write attempt ->", r2.content[0].text[:120])
            r3 = await s.call_tool("list_tables", {})
            print("list_tables rows:", len(json.loads(r3.content[0].text)))


asyncio.run(main())
