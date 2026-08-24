##### LOGIC OF CONNECTION OF MCP CLIENT WITH MCP SERVER (REMOTE AND LOCAL BOTH)
##### OR  LOGIC OF  BUILDING MCP CLIENT 

import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import ToolMessage

load_dotenv()


#  MCP SERVER CONFIG
SERVERS = {
    # LOCAL : 
    "expense": {
        "transport": "stdio",
        "command": "/home/ayush-paliwal/.local/bin/uv",
        "args": [
            "--directory",
            "/media/ayush-paliwal/PROJECTS/FastMcp-ExpenseTrackerRemote",
            "run",
            "fastmcp",
            "run",
            "expenseTracker/main.py"
        ]
    },
    # REMOTE WEATHER MCP
    "weather": {
        "transport": "streamable_http",
        "url": "https://open-meteo.caseyjhand.com/mcp"
    }
}


async def main():

    # Create MCP client
    client = MultiServerMCPClient(SERVERS)

    # Fetch MCP tools
    tools = await client.get_tools()

    # Store tools by name
    named_tools = {}

    for tool in tools:
        named_tools[tool.name] = tool

    print("Available tools:")
    print(named_tools.keys())

    # Create Gemini
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0
    )

    # Give Gemini access to MCP tools
    llm_with_tools = llm.bind_tools(tools)

    # User query
    prompt = "What is the weather in Dehradun, Uttarakhand ?"

    # Ask Gemini which tool(s) should be used
    response = await llm_with_tools.ainvoke(prompt)

    print("Tool calls:", response.tool_calls)

    # If Gemini doesn't call any tool
    if not response.tool_calls:
        print("Final response:", response.content)
        return

    # Store all tool results
    tool_messages = []

    # Handle one or multiple tool calls
    for tc in response.tool_calls:

        selected_tool = tc["name"]
        selected_tool_args = tc["args"]
        selected_tool_id = tc["id"]

        print("Selected tool:", selected_tool)
        print("Arguments:", selected_tool_args)

        # Find the MCP tool
        tool = named_tools[selected_tool]

        # Execute MCP tool
        tool_result = await tool.ainvoke(selected_tool_args)

        print("Tool result:", tool_result)

        # Convert result into ToolMessage
        tool_message = ToolMessage(
            content=str(tool_result),
            tool_call_id=selected_tool_id
        )

        tool_messages.append(tool_message)

    # Send original response + ALL tool results back to Gemini
    final_response = await llm_with_tools.ainvoke(
        [
            ("user", prompt),
            response,
            *tool_messages
        ]
    )

    print("Final response:", final_response.content)


if __name__ == "__main__":
    asyncio.run(main())