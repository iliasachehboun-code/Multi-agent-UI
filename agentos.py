
from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai import OpenAIChat
from agno.os import AgentOS
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.yfinance import YFinanceTools

DB_FILE = "agents.db"

web_agent = Agent(
    id="web-agent",
    name="Web Agent",
    model=OpenAIChat(id="gpt-5-mini"),
    tools=[DuckDuckGoTools()],
    db=SqliteDb(db_file=DB_FILE),
    add_history_to_context=True,
    add_datetime_to_context=True,
    markdown=True,
)

finance_agent = Agent(
    id="finance-agent",
    name="Finance Reasoning Agent",
    model=OpenAIChat(id="gpt-5-mini"),
    tools=[YFinanceTools()],
    db=SqliteDb(db_file=DB_FILE),
    add_history_to_context=True,
    add_datetime_to_context=True,
    markdown=True,
)

agent_os = AgentOS(agents=[web_agent, finance_agent])
app = agent_os.get_app()

if __name__ == "__main__":

    agent_os.serve("agentos:app", host="0.0.0.0", port=7777, reload=True)
