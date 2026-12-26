# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # CrewAI API Tutorial
#
# This notebook introduces the core CrewAI abstractions used to create a
# multi-agent workflow:
#
# - `Agent`: defines a specialized AI team member.
# - `Task`: describes work assigned to an agent.
# - `Crew`: groups agents and tasks into one workflow.
# - `Process`: determines the order in which tasks execute.
#
# We will build a sequential two-agent crew. A technical researcher will prepare
# notes about a topic, and a technical writer will use those notes to produce a
# beginner-friendly explanation.

# %% [markdown]
# ## 1. Import the reusable utilities
#
# The project keeps common CrewAI setup logic in `crewai_utils.py`. This avoids
# repeating agent, task, and crew construction code across notebooks.

# %%
import os

import crewai_utils as crut

# %% [markdown]
# ## 2. Create specialized agents
#
# Each agent has a role, goal, and backstory. These fields guide how the language
# model approaches its assigned work.
#
# The model name is read from the `CREWAI_MODEL` environment variable. API keys
# must also be supplied through environment variables and should never be written
# directly in the notebook.

# %%
llm = os.getenv("CREWAI_MODEL")

researcher = crut.create_agent(
    role="Technical Researcher",
    goal="Prepare accurate and concise technical notes about a given topic.",
    backstory=(
        "You analyze technical subjects and organize the important ideas "
        "before they are presented to a general audience."
    ),
    llm=llm,
    verbose=True,
)

writer = crut.create_agent(
    role="Technical Writer",
    goal="Turn technical research into a clear beginner-friendly explanation.",
    backstory=(
        "You specialize in explaining complex technical ideas using simple "
        "language and practical examples."
    ),
    llm=llm,
    verbose=True,
)

# %% [markdown]
# ## 3. Define the tasks
#
# The research task runs first. The writing task lists the research task as
# context, allowing the writer to use the researcher’s output.

# %%
research_task = crut.create_task(
    description=(
        "Prepare concise notes about {topic}. Include its purpose, core "
        "concepts, and one practical use case."
    ),
    expected_output=(
        "A structured list of technical notes containing the purpose, core "
        "concepts, and one practical use case."
    ),
    agent=researcher,
)

writing_task = crut.create_task(
    description=(
        "Use the research notes to write a beginner-friendly explanation of "
        "{topic}. Keep the response under 400 words."
    ),
    expected_output=(
        "A short Markdown explanation with a title, overview, key concepts, "
        "and practical example."
    ),
    agent=writer,
    context=[research_task],
)

# %% [markdown]
# ## 4. Assemble the sequential crew
#
# A sequential process executes tasks in their listed order. The researcher
# completes the first task, and the writer then receives that result as context.

# %%
crew = crut.create_sequential_crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    verbose=True,
)

crew  # noqa: B018

# %% [markdown]
# ## 5. Run the workflow
#
# Choose a topic and execute the crew. Running this cell requires credentials for
# the model provider configured through `CREWAI_MODEL`. For example, an OpenAI
# model requires `OPENAI_API_KEY` to be available in the environment.
#
# Do not save API keys inside this notebook or commit them to Git.

# %%
RUN_LLM = False
topic = "multi-agent systems"

if RUN_LLM:
    result = crut.run_crew(
        crew,
        inputs={"topic": topic},
    )
    print(result)
else:
    print(
        "Crew created successfully. Set RUN_LLM=True after configuring "
        "your model provider credentials."
    )

# %% [markdown]
# ## 6. Create and run a custom tool
#
# Tools allow agents to call deterministic Python functionality instead of
# asking the language model to perform every operation. This small tool counts
# words and runs locally without an API key or model call.

# %%
from crewai.tools import BaseTool


class WordCountTool(BaseTool):
    """Count the words in a text string."""

    name: str = "word_count"
    description: str = "Count the number of words in a supplied text string."

    def _run(self, text: str) -> str:
        """Return the number of whitespace-separated words."""
        return str(len(text.split()))


word_count_tool = WordCountTool()
word_count_tool.run(text="CrewAI coordinates specialized AI agents.")

# %% [markdown]
# ## 7. Build a lightweight Flow
#
# A CrewAI `Flow` coordinates steps and passes the output of one method to the
# next. Unlike the earlier crew, this example does not use an LLM, so it runs
# quickly and does not require credentials.

# %%
from crewai.flow.flow import Flow, listen, start


class TutorialFlow(Flow):
    """Demonstrate a two-step deterministic CrewAI Flow."""

    @start()
    def choose_topic(self):
        """Return the topic passed to the next flow step."""
        return "multi-agent orchestration"

    @listen(choose_topic)
    def format_message(self, topic):
        """Create a message from the previous step's output."""
        return f"Ready to build a CrewAI workflow about {topic}."


tutorial_flow = TutorialFlow()
flow_result = tutorial_flow.kickoff()
print(flow_result)

# %% [markdown]
# ## 8. Compare multi-agent orchestration frameworks
#
# | Framework | Main abstraction | Orchestration style | Best suited for |
# |---|---|---|---|
# | CrewAI | Agents, tasks, crews, and flows | Role-based teams with sequential or hierarchical work | Applications with clear specialist roles and assigned tasks |
# | LangChain | Models, prompts, tools, and chains | Composable LLM application components | General LLM pipelines, retrieval, and tool integration |
# | LangGraph | Nodes, edges, and shared state | Explicit stateful graphs with branching and cycles | Workflows requiring fine-grained control, persistence, or human review |
# | AutoGen | Conversational agents and messages | Agents coordinate primarily through conversation | Flexible multi-agent discussions and code-oriented collaboration |
#
# CrewAI was selected for the FRED project because the problem naturally divides
# into a data researcher, deterministic analyst, and briefing writer. Its
# role-task-crew structure makes those responsibilities explicit, while its tools
# allow numerical calculations to remain deterministic and auditable.
