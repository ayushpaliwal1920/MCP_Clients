### THIS IS THE COMPLETE STREAMLIT APP OF MCP CLIENT ####
### USING SAME LOGIC IN app_clientv1 (where v indicates version)

import asyncio
import streamlit as st

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import ToolMessage
from dotenv import load_dotenv


load_dotenv()


# ============================================================
# MCP SERVER CONFIGURATION
# ============================================================

SERVERS = {

    # LOCAL EXPENSE TRACKER MCP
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


# ============================================================
# MCP CLIENT INITIALIZATION
# ============================================================

@st.cache_resource
def initialize_mcp():

    client = MultiServerMCPClient(SERVERS)

    return client


async def get_mcp_tools():

    client = initialize_mcp()

    tools = await client.get_tools()

    named_tools = {
        tool.name: tool
        for tool in tools
    }

    return tools, named_tools


# ============================================================
# GEMINI
# ============================================================

@st.cache_resource
def initialize_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash"
    )


# ============================================================
# MCP AGENT LOGIC
# ============================================================

async def process_query(prompt):

    tools, named_tools = await get_mcp_tools()

    llm = initialize_llm()

    # Give Gemini access to MCP tools
    llm_with_tools = llm.bind_tools(tools)

    # First request
    response = await llm_with_tools.ainvoke(prompt)

    # No tool required
    if not response.tool_calls:
        return response.content, []

    tool_messages = []
    tool_logs = []

    # Execute selected MCP tools
    for tc in response.tool_calls:

        selected_tool = tc["name"]
        selected_tool_args = tc["args"]
        selected_tool_id = tc["id"]

        tool_logs.append({
            "tool": selected_tool,
            "arguments": selected_tool_args
        })

        # Find MCP tool
        tool = named_tools[selected_tool]

        # Execute MCP tool
        tool_result = await tool.ainvoke(
            selected_tool_args
        )

        tool_logs[-1]["result"] = tool_result

        # Convert result to ToolMessage
        tool_message = ToolMessage(
            content=str(tool_result),
            tool_call_id=selected_tool_id
        )

        tool_messages.append(tool_message)

    # Send tool results back to Gemini
    final_response = await llm_with_tools.ainvoke(
        [
            ("user", prompt),
            response,
            *tool_messages
        ]
    )

    return final_response.content, tool_logs


# ============================================================
# STREAMLIT UI
# ============================================================

st.set_page_config(
    page_title="MCP AI Assistant",
    page_icon="🤖",
    layout="wide"
)


st.title("🤖 MCP AI Assistant")

st.caption(
    "Gemini + Local Expense Tracker MCP + Remote Weather MCP"
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("MCP Servers")

    st.success("🟢 Expense Tracker")
    st.caption("Local • STDIO")

    st.success("🟢 Weather")
    st.caption("Remote • Streamable HTTP")

    st.divider()

    if st.button("🔄 Check MCP Tools"):

        with st.spinner("Loading MCP tools..."):

            try:

                tools, _ = asyncio.run(
                    get_mcp_tools()
                )

                st.success(
                    f"{len(tools)} tools available"
                )

                for tool in tools:
                    st.write(f"• `{tool.name}`")

            except Exception as e:

                st.error(str(e))


# ============================================================
# CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ============================================================
# CHAT INPUT
# ============================================================

prompt = st.chat_input(
    "Ask about expenses, weather, etc..."
)


if prompt:

    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer, tool_logs = asyncio.run(
                    process_query(prompt)
                )

                # Show MCP tool execution
                if tool_logs:

                    with st.expander(
                        "🔧 MCP Tool Execution"
                    ):

                        for log in tool_logs:

                            st.write(
                                f"**Tool:** `{log['tool']}`"
                            )

                            st.write(
                                "**Arguments:**"
                            )

                            st.json(
                                log["arguments"]
                            )

                            st.write(
                                "**Result:**"
                            )

                            st.write(
                                str(log["result"])
                            )

                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                error_message = (
                    f"❌ Error: {str(e)}"
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message
                    }
                )