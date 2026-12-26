# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Semantic Kernel API Overview
#
# - This notebook introduces the Semantic Kernel (SK) API through the
#   `HousingAnalysis` plugin. It uses synthetic data and a scripted model, so
#   it runs offline without an API key.
# - The pedagogical arc:
#   - Create a `Kernel` and register a plugin of `@kernel_function` methods
#   - Invoke kernel functions directly, without a model
#   - Let a `ChatCompletionAgent` choose functions automatically
#   - Inspect the execution trace, including calls that SK rejects
#   - Configure a local or hosted chat model, and optionally call it live

# %%
# %load_ext autoreload
# %autoreload 2

import json
import logging

import semantic_kernel

# %%
import helpers.hnotebook as hnotebook

import UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer_utils as utils
import housing_agent
import housing_kernel
import housing_llm
from housing_plugins.housing_plugin import HousingAnalysisPlugin

# Initialize notebook configuration and logging.
hnotebook.config_notebook()
_LOG = logging.getLogger(__name__)
utils.init_loggers(_LOG)

# Convert `display` into `print()` when running outside IPython.
try:
    from IPython.display import display
except ImportError:
    display = print  # type: ignore

# %% [markdown]
# ## Library Overview
#
# - **What problem it solves**: A language model does not run code itself,
#   and it can misremember or miscalculate numbers. Semantic Kernel lets the
#   model ask for Python functions to be called, runs them, and returns their
#   results to the model.
# - **Key abstraction**: the `Kernel`, which holds plugins. Each plugin is a
#   group of functions that the model may call.
# - **Mental model**:
#
# | Object | Description | Comments |
# |--------|-------------|----------|
# | `Kernel()` | Container for plugins | `kernel.plugins` lists what is registered |
# | `@kernel_function` | Marks a method as callable by the model | The model sees its name, description, and parameters |
# | `kernel.add_plugin(obj, plugin_name=...)` | Registers the kernel functions of an object | Here the plugin is `HousingAnalysis` |
# | `await kernel.invoke(...)` | Calls one function directly | Returns a `FunctionResult`. No model is involved |
# | `ChatCompletionAgent` | Agent that sends the conversation and the tools to a chat service | `get_response()` returns the answer and its thread |
# | `FunctionChoiceBehavior.Auto()` | Lets the model choose which functions to call | The agent runs the calls and sends the results back |
# | Filters | Hooks that run around each function call | Used here to record the execution trace |
#
# - **Key classes**:
#   - `semantic_kernel.Kernel`
#   - `semantic_kernel.functions.kernel_function`
#   - `semantic_kernel.agents.ChatCompletionAgent`
#   - `semantic_kernel.connectors.ai.function_choice_behavior.FunctionChoiceBehavior`
#   - `semantic_kernel.connectors.ai.open_ai.OpenAIChatCompletion`, the chat
#     service used for both Ollama and Groq

# %% [markdown]
# # Part 1: Kernel and Plugin
#
# - SK connects a language model to your own code.
# - The `Kernel` holds plugins. A plugin is a group of Python methods marked
#   with `@kernel_function`, each with a name and a description.
# - The model never runs code. It asks the kernel to call a function, and the
#   kernel runs it and returns the result.
# - Here the plugin trains and explains two regression models. Every number
#   in an answer should come from Python, not from the model's memory.

# %% [markdown]
# ## Cell 1.1: Load synthetic housing data

# %%
# Build a small dataset with the UCI column names. No download is needed.
X, y = utils.cell1_1_synthetic_housing_data()
print("X.shape=", X.shape)
print("y.name=", y.name)
display(X.head(3))
# Outcome: 200 rows and the 6 UCI features. The price depends only on
# distance, house age, and convenience stores.

# %% [markdown]
# ## Cell 1.2: Create a kernel and register the plugin

# %%
# The plugin takes a data loader, so the same code runs on synthetic or UCI
# data.
plugin = HousingAnalysisPlugin(
    data_loader=utils.cell1_1_synthetic_housing_data
)
# Register the plugin's kernel functions under one plugin name.
kernel = semantic_kernel.Kernel()
_ = kernel.add_plugin(plugin, plugin_name=housing_kernel.PLUGIN_NAME)
print("kernel.plugins=", list(kernel.plugins))
# Outcome: one plugin, `HousingAnalysis`. `housing_kernel.create_kernel()`
# wraps these two lines and is used in the next parts.

# %% [markdown]
# ## Cell 1.3: Inspect the functions the model can call

# %%
# The name, parameters, and description are all the model knows about each
# function.
display(utils.cell1_3_functions_frame(kernel, housing_kernel.PLUGIN_NAME))
# Outcome: 6 functions without parameters. The descriptions tell the model
# when to call each one.

# %% [markdown]
# # Part 2: Invoke Kernel Functions Directly
#
# - `kernel.invoke()` calls a function by plugin and function name. No model
#   is involved.
# - SK is asynchronous. In async code you write `await kernel.invoke(...)`.
#   The notebook wraps each call in `utils.run_async()`, which works in
#   Jupyter and when the paired `.py` file runs as a script.
# - Calling functions directly is a good way to test a plugin before an agent
#   uses it.
# - Each function returns JSON, and the model reads this JSON.

# %% [markdown]
# ## Cell 2.1: Summarize the dataset

# %%
# Invoke `dataset_summary` through the kernel.
result = utils.run_async(
    kernel.invoke(
        plugin_name=housing_kernel.PLUGIN_NAME, function_name="dataset_summary"
    )
)
summary = json.loads(str(result))
print("summary=", summary)
# Outcome: 200 rows, 6 features, and no missing values.

# %% [markdown]
# ## Cell 2.2: Compare the two models

# %%
# Train Linear Regression and Random Forest on the same split and score them
# on the test set.
result = utils.run_async(
    kernel.invoke(
        plugin_name=housing_kernel.PLUGIN_NAME, function_name="compare_models"
    )
)
display(utils.cell2_2_comparison_frame(str(result)).round(4))
# Outcome: Linear Regression has lower errors and a higher R2 here. This is
# expected, because the synthetic price is a linear function of the features.

# %% [markdown]
# ## Cell 2.3: Explain the models

# %%
# `explain_models` reuses the models trained by `compare_models`.
result = utils.run_async(
    kernel.invoke(
        plugin_name=housing_kernel.PLUGIN_NAME, function_name="explain_models"
    )
)
explanation = str(result)
display(utils.cell2_3_coefficients_frame(explanation).round(4))
# Outcome: each coefficient is the price change for one unit of a feature.
# The units differ (meters, years, degrees), so coefficient sizes cannot rank
# features.

# %%
# Random Forest importances are ranked from highest to lowest.
display(utils.cell2_3_importances_frame(explanation).round(4))
# Outcome: distance to the MRT station ranks first. This matches how the
# synthetic price was built.

# %%
# The result also includes caveats that the model must respect.
for note in json.loads(explanation)["notes"]:
    print("-", note)
# Outcome: the caveats are part of the function result, so the model reads
# them together with the numbers.

# %% [markdown]
# ## Cell 2.4: Results are cached per plugin

# %%
# Call each function twice on a new plugin that counts data loads.
loader = utils.CountingLoader()
cached_kernel = housing_kernel.create_kernel(
    HousingAnalysisPlugin(data_loader=loader)
)
for function_name in ["dataset_summary", "compare_models", "explain_models"] * 2:
    _ = utils.run_async(
        cached_kernel.invoke(
            plugin_name=housing_kernel.PLUGIN_NAME, function_name=function_name
        )
    )
print("loader.calls=", loader.calls)
# Outcome: 6 function calls load the data only once. The models are also
# trained once, so repeated calls return the same numbers.

# %% [markdown]
# # Part 3: Automatic Function Calling
#
# - A `ChatCompletionAgent` sends the question and the function descriptions
#   to a chat model.
# - With `FunctionChoiceBehavior.Auto()`, the model can reply with function
#   calls. SK runs them and sends the results back. This repeats until the
#   model writes a final answer.
# - `utils.ScriptedChatService` stands in for the model. It replays fixed
#   function calls, so the run is offline and repeatable. Everything else is
#   real SK code.

# %% [markdown]
# ## Cell 3.1: Create the agent

# %%
# A scripted model that first calls `compare_models`, then answers from its
# result.
service = utils.ScriptedChatService(
    [["compare_models"], utils.cell3_1_answer_best_model]
)
agent = housing_agent.create_agent(service, kernel)
print("type(agent)=", type(agent).__name__)
# Outcome: a `ChatCompletionAgent` that uses the scripted model and the
# kernel with the `HousingAnalysis` plugin.

# %%
# Inspect how the agent lets the model call functions.
behavior = agent.function_choice_behavior
print("type(behavior)=", type(behavior).__name__)
print("behavior.type_=", behavior.type_)
print(
    "behavior.maximum_auto_invoke_attempts=",
    behavior.maximum_auto_invoke_attempts,
)
print("behavior.filters=", behavior.filters)
# Outcome: `Auto` behavior with at most 8 function-calling requests per run.
# Only `HousingAnalysis` functions are offered to the model. `Auto()` also
# sets `auto_invoke_kernel_functions=True`, so SK runs the chosen functions
# itself instead of returning the calls to us.

# %% [markdown]
# ## Cell 3.2: Ask a question

# %%
# The agent sends the question, runs the requested function, and returns
# the final answer.
response = utils.run_async(
    agent.get_response("Which model performs better?")
)
print("answer=", response.message.content)
print("service.offered_functions=", service.offered_functions)
print("service.requests=", service.requests)
# Outcome: the answer quotes the Linear Regression scores from Cell 2.2.
# The model saw all 6 functions and made 2 requests.

# %% [markdown]
# ## Cell 3.3: Read the conversation

# %%
# The thread holds every message exchanged with the model.
messages = utils.run_async(utils.thread_messages(response.thread))
display(utils.cell3_3_messages_frame(messages))
# Outcome: the user question, the model's function call, the function
# result returned by SK, and the final answer.

# %% [markdown]
# # Part 4: Execution Traces
#
# - `housing_agent.run_agent()` wraps the agent and attaches an
#   `ExecutionTrace` through SK filters.
# - The trace records which functions ran, in which model request, and
#   whether they succeeded.
# - It also records calls that SK rejected before running them.

# %% [markdown]
# ## Cell 4.1: Run a two-step request

# %%
# The scripted model calls one function per request, then answers.
service = utils.ScriptedChatService(
    [["dataset_summary"], ["compare_models"], lambda history: "Done."]
)
run_result = utils.run_async(
    housing_agent.run_agent(
        "Describe the data, then compare the models.",
        service=service,
        kernel=housing_kernel.create_kernel(plugin),
    )
)
print("run_result.trace.function_names=", run_result.trace.function_names)
# Outcome: both functions ran, in the order the model requested them.

# %% [markdown]
# ## Cell 4.2: Inspect the executed calls

# %%
# One row per call. Timings are left out so that the output is repeatable.
display(utils.cell4_2_trace_frame(run_result.trace))
# Outcome: steps 1 and 2 come from requests 0 and 1. Both have status `ok`.

# %% [markdown]
# ## Cell 4.3: Record a rejected call

# %%
# Replay a real Groq response. The first call passes the invalid arguments
# `{"": {}}`, and the model then retries with `{}`.
service = utils.ScriptedChatService(
    [
        [("dataset_summary", '{"": {}}')],
        [("dataset_summary", "{}")],
        lambda history: "The dataset has 200 rows.",
    ]
)
run_result = utils.run_async(
    housing_agent.run_agent(
        "How many rows?",
        service=service,
        kernel=housing_kernel.create_kernel(plugin),
    )
)
display(utils.cell4_3_attempts_frame(run_result.trace))
# Outcome: SK rejected the first call before running it and told the model
# why. The retry in request 1 was executed.

# %% [markdown]
# # Part 5: Chat Model Configuration
#
# - `housing_llm` builds an SK chat service from environment variables or
#   from a `.env` file that Git ignores.
# - Supported providers are a local Ollama server (the free default), Groq's
#   free tier, and OpenAI.
# - The scripted model above can replace any of them.

# %% [markdown]
# ## Cell 5.1: Default local configuration

# %%
# Pass an explicit empty environment so the result does not depend on this
# machine.
config = housing_llm.load_llm_config(env={})
print("config=", config)
# Outcome: Ollama with `qwen3:4b` at the Docker host address. No API key is
# needed.

# %% [markdown]
# ## Cell 5.2: Hosted configuration hides the API key

# %%
# Use a placeholder key. The configuration stores it but never prints it.
env = {"HOUSING_LLM_PROVIDER": "groq", "GROQ_API_KEY": "placeholder-key"}
config = housing_llm.load_llm_config(env=env)
print("config=", config)
print("'placeholder-key' in repr(config)=", "placeholder-key" in repr(config))
# Outcome: Groq with `openai/gpt-oss-120b`. The key does not appear in the
# printed configuration.

# %% [markdown]
# ## Cell 5.3: A missing key fails early

# %%
# Selecting Groq without a key raises before any request is sent.
try:
    housing_llm.load_llm_config(env={"HOUSING_LLM_PROVIDER": "groq"})
except ValueError as exc:
    print("ValueError:", exc)
# Outcome: a clear configuration error instead of a failed request.

# %% [markdown]
# ## Cell 5.4: Optional live call
#
# - Set `RUN_LIVE = True` to send one question to the model configured in
#   `.env`. Without a `.env` file, this is the local Ollama server.
# - The call still uses the synthetic data. Live answers vary between runs.

# %%
RUN_LIVE = False
if RUN_LIVE:
    # Build the configured chat service and check that it can be reached.
    live_config = housing_llm.load_llm_config()
    if utils.cell5_4_is_llm_available(live_config):
        live_result = utils.run_async(
            housing_agent.run_agent(
                "Which model performs better on the test set?",
                service=housing_llm.create_chat_service(live_config),
                kernel=housing_kernel.create_kernel(plugin),
            )
        )
        print("answer=", live_result.answer)
        print(live_result.trace.format())
    else:
        print("No chat model is reachable:", live_config.provider)
else:
    print("Skipped the live call: set RUN_LIVE = True to run it.")
# Outcome: skipped by default, so the notebook stays offline and repeatable.

# %% [markdown]
# ## Summary: The Mental Model
#
# - The `Kernel` holds plugins, and the model knows each `@kernel_function`
#   only by its name, description, and parameters.
# - Kernel functions are ordinary Python code, so `kernel.invoke()` can test
#   them before any model is involved.
# - With `FunctionChoiceBehavior.Auto()`, the model only requests function
#   calls. The agent runs them through the kernel and sends the results back
#   until the model writes the final answer.
# - Filters see every function call, so the trace shows which functions
#   produced an answer and the answer's numbers can be checked against them.
