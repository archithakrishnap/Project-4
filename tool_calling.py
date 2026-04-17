# day4_tool_calling.py

import json
from typing import Dict, Any

from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.chat_models import ChatOllama
from langgraph.prebuilt import create_react_agent

# -----------------------------
# 🤖 LLM SETUP
# -----------------------------
llm = ChatOllama(model="llama3.2:3b")

# -----------------------------
# 🛠️ TOOL DEFINITIONS
# -----------------------------

@tool
def web_search(query: str) -> str:
    """Search the web for real-time information."""
    search = TavilySearchResults()
    results = search.run(query)
    return results


@tool
def summarize(text: str) -> str:
    """Summarize given text into a short paragraph."""
    prompt = f"Summarize the following text in a short paragraph:\n\n{text}"
    response = llm.invoke(prompt)
    return response.content


@tool
def notes(text: str) -> str:
    """Convert text into structured notes with title and content."""
    prompt = f"""
Convert the following into notes:
Provide output in this format:
Title: <title>
Content: <content>

Text:
{text}
"""
    response = llm.invoke(prompt)
    return response.content


# Tool dictionary for manual loop
TOOLS = {
    "web_search": web_search,
    "summarize": summarize,
    "notes": notes
}

# -----------------------------
# 🔁 MANUAL AGENT LOOP
# -----------------------------

SYSTEM_PROMPT = """
You are an AI agent with access to the following tools:

1. web_search(query: str)
2. summarize(text: str)
3. notes(text: str)

When you need to use a tool, respond ONLY in JSON format:
{"tool": "tool_name", "args": {"param": "value"}}

If you have the final answer, respond as:
{"final_answer": "your answer here"}
"""


def run_manual_agent(query: str):
    print("\n" + "=" * 60)
    print(f"🧑 USER: {query}")

    messages = SYSTEM_PROMPT + f"\nUser Query: {query}\n"

    step = 1

    while True:
        response = llm.invoke(messages)
        output = response.content.strip()

        print(f"\n🤖 Step {step} LLM Output:\n{output}")

        try:
            parsed = json.loads(output)

            # ✅ Final answer
            if "final_answer" in parsed:
                print("\n✅ FINAL ANSWER:\n")
                print(parsed["final_answer"])
                break

            # ✅ Tool call
            tool_name = parsed["tool"]
            args = parsed["args"]

            print(f"\n🛠️ TOOL USED: {tool_name}")

            tool_func = TOOLS.get(tool_name)

            if not tool_func:
                raise ValueError("Tool not found!")

            result = tool_func.invoke(args)

            print(f"\n📤 TOOL RESULT:\n{result}")

            # Feed back to LLM
            messages += f"\nTool Result ({tool_name}): {result}\n"

            step += 1

        except Exception as e:
            print("\n⚠️ Error parsing LLM output:", e)
            break


# -----------------------------
# 🤖 REACT AGENT (BONUS)
# -----------------------------

def run_react_agent():
    print("\n" + "=" * 60)
    print("🚀 RUNNING REACT AGENT\n")

    tools = [web_search, summarize, notes]
    agent = create_react_agent(llm, tools)

    queries = [
        "What is the latest news on OpenAI?",
        "Summarize this paragraph: AI is transforming industries rapidly.",
        "Find latest news on AI agents and summarize it"
    ]

    for q in queries:
        print("\n" + "-" * 50)
        print(f"🧑 USER: {q}")

        response = agent.invoke({"messages": [("user", q)]})

        print("\n🤖 REACT OUTPUT:\n")
        print(response)


# -----------------------------
# 🧪 MAIN EXECUTION
# -----------------------------

if __name__ == "__main__":

    # Query 1 → web_search
    run_manual_agent("What is the latest news on OpenAI?")

    # Query 2 → summarize
    paragraph = """
Artificial Intelligence is transforming industries by automating tasks,
improving efficiency, and enabling innovation across sectors.
"""
    run_manual_agent(f"Summarize this paragraph: {paragraph}")

    # Query 3 → web_search + summarize
    run_manual_agent("Find the latest news on AI agents and summarize it")

    # Bonus: ReAct Agent
    run_react_agent()