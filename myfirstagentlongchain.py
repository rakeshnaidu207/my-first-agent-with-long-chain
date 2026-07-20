"""
A small, single-file LangChain agent.

Pieces used (all in one file, top to bottom, so it's easy to follow):
  1. Pydantic        -> validates the user's input before it reaches the chain
  2. @tool decorator  -> gives the agent two abilities (weather, calculator)
  3. Model            -> Google Gemini
  4. Prompt           -> a ReAct (Reasoning + Acting) prompt: think, act,
                         read the result, then answer
  5. Chain            -> prompt + model + tools, wired together as an agent
  6. Memory           -> remembers the conversation so far
  7. Output           -> printed to the screen every time you type a message

Flow: you type a message -> it's validated -> sent through the chain
(prompt + model + memory) -> the reply is printed. If a call fails, it
retries a few times before showing a friendly error message.

Setup:
    pip install langchain langchain-google-genai langchain-community python-dotenv pydantic
    export GOOGLE_API_KEY="your-gemini-api-key"
    python agent.py
"""

import os
import time
import json

from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.chat_message_histories import ChatMessageHistory

load_dotenv()
# add this right after load_dotenv(), before creating the llm
if os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# ---------------------------------------------------------------------------
# 1. PYDANTIC — validates what the user typed before we use it
# ---------------------------------------------------------------------------
class UserMessage(BaseModel):
    text: str = Field(..., min_length=1, description="The message the user typed")


# ---------------------------------------------------------------------------
# 2. TOOLS — small functions the agent is allowed to call
# ---------------------------------------------------------------------------
@tool
def get_weather(city: str) -> str:
    """Returns the current weather for a city, e.g. 'Tokyo' or 'London'."""
    weather_data = {
        "Tokyo": {"temp": 18, "condition": "Rainy", "humidity": 85},
        "London": {"temp": 12, "condition": "Cloudy", "humidity": 70},
        "New York": {"temp": 25, "condition": "Sunny", "humidity": 45},
    }
    data = weather_data.get(city, {"temp": 20, "condition": "Unknown", "humidity": 50})
    return json.dumps({"city": city, **data})


@tool
def calculator(expression: str) -> str:
    """Evaluates a basic math expression like '12 * 4 + 1'. Use this for any math question."""
    allowed_characters = "0123456789+-*/.() "
    if not all(ch in allowed_characters for ch in expression):
        return "I can only evaluate plain numbers and + - * / ( )."
    try:
        return str(eval(expression, {"__builtins__": {}}))  # blanked builtins = safe arithmetic only
    except Exception as e:
        return f"Couldn't calculate that: {e}"


TOOLS = [get_weather, calculator]


# ---------------------------------------------------------------------------
# 3. MODEL — Google Gemini
# ---------------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GOOGLE_MODEL", "gemini-flash-latest"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)


# ---------------------------------------------------------------------------
# 4. PROMPT — classic ReAct format (Reasoning + Acting)
# ---------------------------------------------------------------------------
REACT_TEMPLATE = """Answer the question as best you can. You have access to these tools:

{tools}

Use exactly this format:

Question: the question you must answer
Thought: reason about what to do next
Action: the tool to use, must be one of [{tool_names}]
Action Input: the input to the tool
Observation: the result of the tool
... (this Thought/Action/Action Input/Observation can repeat as needed)
Thought: I now know the final answer
Final Answer: the final answer to the question

Conversation so far:
{history}

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(REACT_TEMPLATE)


# ---------------------------------------------------------------------------
# 5. CHAIN — prompt + model + tools, wired together as a ReAct agent
# ---------------------------------------------------------------------------
agent = create_react_agent(llm, TOOLS, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,  # prints each Thought/Action/Observation step, like the reference example
    handle_parsing_errors=True,  # keep going even if the model slips on formatting
)


# ---------------------------------------------------------------------------
# 6. MEMORY — remembers everything said in this run
# ---------------------------------------------------------------------------
memory = ChatMessageHistory()


def _history_as_text() -> str:
    """The ReAct prompt above is plain text, so turn memory into a transcript."""
    if not memory.messages:
        return "(no previous messages)"
    return "\n".join(
        f"{'Human' if m.type == 'human' else 'AI'}: {m.content}" for m in memory.messages
    )


# ---------------------------------------------------------------------------
# 7. OUTPUT — one turn: validate -> chain (prompt+model+memory) -> print
# ---------------------------------------------------------------------------
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2


def ask(user_text: str) -> str:
    """Runs the chain once and returns the reply, retrying on failure."""
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = agent_executor.invoke(
                {"input": user_text, "history": _history_as_text()}
            )
            reply = result["output"]

            # save this turn to memory for the next question
            memory.add_user_message(user_text)
            memory.add_ai_message(reply)
            return reply

        except Exception as e:
            last_error = str(e)
            print(f"[warning] attempt {attempt}/{MAX_RETRIES} failed: {last_error}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    return f"Sorry, something went wrong after {MAX_RETRIES} attempts: {last_error}"


def main():
    print("Simple Gemini + ReAct agent. Type 'exit' to quit.\n")
    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # validate input with pydantic before it goes anywhere
        try:
            message = UserMessage(text=user_text)
        except ValidationError as e:
            print(f"[error] Invalid message: {e}")
            continue

        reply = ask(message.text)
        print(f"Assistant: {reply}\n")


if __name__ == "__main__":
    main()