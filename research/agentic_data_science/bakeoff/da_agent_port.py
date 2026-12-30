"""
DA-Agent (DA-Code, EMNLP 2024) running locally instead of in Docker.

DA-Agent's design is kept unchanged: its system prompt, its action space (Bash,
Python, SQL, Terminate) and their parsing, and its think-act loop with a bounded
memory. Two parts are replaced so it runs in the Bake-off:
- the model call: LiteLLM on the shared model (`BAKEOFF_MODEL`), instead of
  DA-Code's `call_llm` (Azure, DashScope, Groq, Gemini)
- the sandbox: the task's working directory with a subprocess per action and a
  60-second limit, instead of a Docker container; observations are truncated
  at 3000 characters, as in DA-Code

Copied verbatim from https://github.com/yiyihum/da-code, commit b211daf
(`da_agent/agent/action.py`, `da_agent/agent/prompts.py`,
`da_agent/configs/sql_template.py`); the loop follows
`da_agent/agent/agents.py` (`PromptAgent`).

MIT License, Copyright (c) 2024 Jianwen Luo.
"""

import logging
import os
import re
import shutil
import subprocess
import sys
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_LOG = logging.getLogger(__name__)

# From `da_agent/envs/da_agent.py`.
DEFAULT_TIME_OUT = 60
MAX_OBS_LENGTH = 3000

# #############################################################################
# Actions, verbatim from `da_agent/agent/action.py`
# #############################################################################


def remove_quote(text: str) -> str:
    """ 
    If the text is wrapped by a pair of quote symbols, remove them.
    In the middle of the text, the same quote symbol should remove the '/' escape character.
    """
    for quote in ['"', "'", "`"]:
        if text.startswith(quote) and text.endswith(quote):
            text = text[1:-1]
            text = text.replace(f"\\{quote}", quote)
            break
    return text.strip()


@dataclass
class Action(ABC):
    
    action_type: str = field(
        repr=False,
        metadata={"help": 'type of action, e.g. "exec_code", "create_file", "terminate"'}
    )


    @classmethod
    def get_action_description(cls) -> str:
        return """
Action: action format
Description: detailed definition of this action type.
Usage: example cases
Observation: the observation space of this action type.
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Any]:
        raise NotImplementedError

@dataclass
class Bash(Action):

    action_type: str = field(
        default="exec_code",
        init=False,
        repr=False,
        metadata={"help": 'type of action, c.f., "exec_code"'}
    )

    code: str = field(
        metadata={"help": 'command to execute'}
    )

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Bash Action
* Signature: Bash(code="shell_command")
* Description: This action string will execute a valid shell command in the `code` field. Only non-interactive commands are supported. Commands like "vim" and viewing images directly (e.g., using "display") are not allowed.
* Example: Bash(code="ls -l")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'Bash\(code=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            code = matches[-1]
            return cls(code=remove_quote(code))
        return None
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(code="{self.code}")'

@dataclass
class Python(Action):

    action_type: str = field(
        default="python_snippet",
        init=False,
        repr=False,
        metadata={"help": 'type of action, c.f., "python_snippet"'}
    )

    code: str = field(
        metadata={"help": 'executable python commands or snippets'}
    )

    filepath: Optional[str] = field(
        default=None,
        metadata={"help": 'name of file to create'}
    )

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Python Action
* Signature: Python(file_path="path/to/python_file"):
```python
executable_python_code
```
* Description: This action will create a python file in the field `file_path` with the content wrapped by paired ``` symbols. If the file already exists, it will be overwritten. After creating the file, the python file will be executed. 
* Example: Python(file_path="./hello_world.py"):
```python
print("Hello, world!")
```
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        pattern=[r'Python\(file_path=(.*?)\).*?```python[ \t]*(\w+)?[ \t]*\r?\n(.*)[\r\n \t]*```',r'Python\(file_path=(.*?)\).*?```[ \t]*(\w+)?[ \t]*\r?\n(.*)[\r\n \t]*```',
                 r'Python\(filepath=(.*?)\).*?```python[ \t]*(\w+)?[ \t]*\r?\n(.*)[\r\n \t]*```',r'Python\(filepath=(.*?)\).*?```[ \t]*(\w+)?[ \t]*\r?\n(.*)[\r\n \t]*```']
        for p in pattern:
            matches = re.findall(p, text, flags=re.DOTALL)
            if matches:
                filepath = matches[-1][0].strip()
                code = matches[-1][2].strip()
                return cls(code=code, filepath=remove_quote(filepath))
        return None
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(file_path="{self.filepath}"):\n```python\n{self.code}\n```'

@dataclass
class SQL(Action):

    action_type: str = field(
        default="sql_command",
        init=False,
        repr=False,
        metadata={"help": 'type of action, c.f., "sql_command"'}
    )

    code: str = field(
        metadata={"help": 'SQL command to execute'}
    )

    file_path: str = field(
        default=None,
        metadata={"help": 'path to the database file'}
    )

    output: str = field(
        default=None,
        metadata={"help": 'output file path or "direct"'}
    )

    @classmethod
    def get_action_description(cls) -> str:
        return """
## SQL Action
* Signature: SQL(file_path="path/to/database_file", command="sql_command", output="path/to/output_file.csv" or "direct")
* Description: Executes an SQL command on the specified database file. If `output` is set to a file path, the results are saved to this CSV file; if set to 'direct', results are displayed directly.
* Constraints:
  - The database file must be accessible and in a format compatible with SQLite (e.g., .sqlite, .db).
  - SQL commands must be valid and safely formatted to prevent security issues such as SQL injection.
* Examples:
  - Example1: SQL(file_path="data.sqlite", command="SELECT name FROM sqlite_master WHERE type='table'", output="directly")
  - Example2: SQL(file_path="data.db", command="SELECT * FROM users", output="users_output.csv")
"""

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'SQL\(file_path=(.*?), command=(.*?), output=(.*?)\)', text, flags=re.DOTALL)
        if matches:
            file_path, command, output = (item.strip() for item in matches[-1])
            return cls(file_path=remove_quote(file_path), code=remove_quote(command), output=remove_quote(output))
        return None

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(file_path="{self.file_path}", command="{self.code}", output="{self.output}")'


@dataclass
class Terminate(Action):

    action_type: str = field(
        default="terminate",
        init=False,
        repr=False,
        metadata={"help": "terminate action representing the task is finished, or you think it is impossible for you to complete the task"}
    )

    output: Optional[str] = field(
        default=None,
        metadata={"help": "answer to the task or output file path or 'FAIL', if exists"}
    )

    code : str = field(
        default=''
    )

    @classmethod
    def get_action_description(cls) -> str:
        return """
## Terminate Action
* Signature: Terminate(output="literal_answer_or_output_path")
* Description: This action denotes the completion of the entire task and returns the final answer or the output file/folder path. Make sure the output file is located in the initial workspace directory.
* Examples:
  - Example1: Terminate(output="New York")
  - Example2: Terminate(output="result.csv")
  - Example3: Terminate(output="FAIL")
"""

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(output="{self.output}")'

    @classmethod
    def parse_action_from_text(cls, text: str) -> Optional[Action]:
        matches = re.findall(r'Terminate\(output=(.*)\)', text, flags=re.DOTALL)
        if matches:
            output = matches[-1]
            return cls(output=unescape_output(remove_quote(output)))
        return None


def unescape_output(output: str) -> str:
    """
    Turn the characters `\\n` and `\\"` of a one-line output into what they mean.

    The model writes the answer as a Python string, e.g.
    `Terminate(output="{\\n  \\"x\\": [1]\\n}")`. Read as is, such JSON cannot be parsed
    and a right answer scores 0. An output with real line breaks is not escaped.
    """
    if not output or "\n" in output:
        return output
    return output.replace("\\n", "\n").replace('\\"', '"')


# #############################################################################
# Prompts, verbatim from `da_agent/agent/prompts.py` and `configs/sql_template.py`
# #############################################################################

SYS_PROMPT_IN_OUR_CODE = """# CONTEXT #
You are a data scientist proficient in analyzing data. You excel at using Bash commands and Python code to solve data-related problems. You are working in a Bash environment with all necessary Python libraries installed. If you need to install additional libraries, you can use the 'pip install' command. You are starting in the {work_dir} directory, which contains all the data needed for your tasks. You can only use the actions provided in the ACTION SPACE to solve the task. The maximum number of steps you can take is {max_steps}.

# ACTION SPACE #
{action_space}

# NOTICE #
1. You need to fully understand the action space and its arguments before using it.
2. You should first understand the environment and conduct data analysis on the given data before handling the task.
3. You can't take some problems for granted. For example, you should check the existence of files before reading them.
4. If the function execution fails, you should analyze the error and try to solve it.
5. For challenging tasks like ML, you may need to verify the correctness of the method by checking the accuracy or other metrics, and try to optimize the method.
6. Before finishing the task, ensure all instructions are met and verify the existence and correctness of any generated files.

# RESPONSE FROMAT # 
For each task input, your response should contain:
1. One analysis of the task and the current environment, reasoning to determine the next action (prefix "Thought: ").
2. One action string in the ACTION SPACE (prefix "Action: ").

# EXAMPLE INTERACTION #
Observation: ...(the output of last actions, as provided by the environment and the code output, you don't need to generate it)

Thought: ...
Action: ...

# TASK #
{task}
"""

SQL_TEMPLATE = """
import sqlite3
import pandas as pd
import os

def execute_sql(file_path, command, output_path):
    # make sure the file path is correct
    if not os.path.exists(file_path):
        print(f"ERROR: File not found: {{file_path}}")
        return

    # Connect to the SQLite database
    conn = sqlite3.connect(file_path)
    
    try:
        # Execute the SQL command and fetch the results
        df = pd.read_sql_query(command, conn)
        
        # Check if the output should be saved to a CSV file or printed directly
        if output_path.lower().endswith(".csv"):
            df.to_csv(output_path, index=False)
            print(f"Output saved to: {{output_path}}")
        else:
            print(df)
    except Exception as e:
        print(f"ERROR: {{e}}")
    finally:
        # Close the connection to the database
        conn.close()

# Example usage
file_path = "{file_path}"  # Path to your SQLite database file
command = "{code}"             # SQL command to be executed
output_path = "{output}" # Path to save the output as a CSV or "directly"

execute_sql(file_path, command, output_path)

"""


# #############################################################################
# Local environment: replaces `DA_Agent_Env` + `PythonController` (Docker)
# #############################################################################


class LocalEnv:
    """
    Run DA-Agent actions in a local working directory.

    Mirrors `DA_Agent_Env.step` and `PythonController`: a `cd` command changes
    the working directory, a Python action writes its file and runs it, an SQL
    action runs `SQL_TEMPLATE`, and every observation is truncated.
    """

    def __init__(self, work_dir: str, timeout_s: int = DEFAULT_TIME_OUT) -> None:
        self.root = os.path.abspath(work_dir)
        self.work_dir = self.root
        self.timeout_s = timeout_s
        # Git Bash on Windows, bash elsewhere; plain shell as a last resort.
        self._bash = shutil.which("bash")

    def step(self, action: Action) -> Tuple[str, bool]:
        done = False
        if isinstance(action, Bash):
            obs = self._command(action.code) or "Command executed successfully. No output."
        elif isinstance(action, SQL):
            obs = self._sql(action) or "SQL command executed successfully. No output."
        elif isinstance(action, Python):
            obs = self._python(action) or f"{action.filepath} executed successfully. No output."
        elif isinstance(action, Terminate):
            obs, done = "Terminate", True
        else:
            raise ValueError(f"Unrecognized action type {action.action_type} !")
        if len(obs) > MAX_OBS_LENGTH:
            obs = (
                obs[:MAX_OBS_LENGTH]
                + "\n[Observation too long, truncated; Try other commands to get the left part.]"
            )
        return obs, done

    def _run(self, args, shell: bool = False) -> str:
        try:
            out = subprocess.run(
                args, cwd=self.work_dir, shell=shell, capture_output=True,
                text=True, errors="ignore", timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            return "Action execution time exceeded!"
        return (out.stdout + out.stderr).strip()

    def _command(self, command: str) -> str:
        if "venv" in command:
            return (
                "Creating a new python environment is not allowed in the container. "
                "You can use 'pip install' to install the required packages."
            )
        if command.strip().startswith("cd "):
            target = command.strip()[3:].split("&&")[0].strip()
            new_dir = os.path.abspath(os.path.join(self.work_dir, target))
            if os.path.isdir(new_dir):
                self.work_dir = new_dir
            return f"The command to change directory to {self.work_dir} is executed successfully."
        if self._bash:
            return self._run([self._bash, "-c", command])
        return self._run(command, shell=True)

    def _python(self, action: Python) -> str:
        path = os.path.join(self.work_dir, action.filepath or "script.py")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(action.code)
        return self._run([sys.executable, path])

    def _sql(self, action: SQL) -> str:
        script = SQL_TEMPLATE.format(
            file_path=action.file_path, code=action.code, output=action.output
        )
        path = os.path.join(self.root, "_temp_sql_script.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        return self._run([sys.executable, path])


# #############################################################################
# Agent loop: follows `PromptAgent` in `da_agent/agent/agents.py`
# #############################################################################


_ACTIONS = [Bash, Python, SQL, Terminate]


def parse_action(output: str) -> Optional[Action]:
    """
    Parse an action from a model response, as `PromptAgent.parse_action` does.
    """
    action_string = ""
    patterns = [
        r'["\']?Action["\']?:? (.*?)Observation',
        r'["\']?Action["\']?:? (.*?)Thought',
        r'["\']?Action["\']?:? (.*?)$',
        r"^(.*?)Observation",
    ]
    for p in patterns:
        match = re.search(p, output or "", flags=re.DOTALL)
        if match:
            action_string = match.group(1).strip()
            break
    if action_string == "":
        action_string = (output or "").strip()
    for text in (action_string, action_string.replace("\\_", "_").replace("'''", "```")):
        for action_cls in _ACTIONS:
            action = action_cls.parse_action_from_text(text)
            if action is not None:
                return action
    return None


def run_da_agent(
    task: str,
    work_dir: str,
    complete,
    max_steps: int = 20,
    max_memory_length: int = 15,
) -> Dict[str, Any]:
    """
    Run DA-Agent on one task.

    :param task: task text inserted in DA-Agent's system prompt
    :param work_dir: directory with the task's data files
    :param complete: function(messages) -> response text; the model call
    :param max_steps, max_memory_length: DA-Code `run.py` defaults
    :return: dict with `done`, `answer` (the `Terminate` output), `steps`, and
        the `trajectory` of (response, observation)
    """
    env = LocalEnv(work_dir)
    action_space = "".join(cls.get_action_description() for cls in _ACTIONS)
    system = SYS_PROMPT_IN_OUR_CODE.format(
        work_dir=env.root, action_space=action_space, task=task, max_steps=max_steps
    )
    history: List[Dict[str, str]] = [{"role": "system", "content": system}]
    obs = "You are in the folder now."
    trajectory = []
    retry_count = 0
    last_action = None
    repeat_action = False
    for step_idx in range(max_steps):
        messages = history + [{"role": "user", "content": f"Observation: {obs}\n"}]
        response = (complete(messages) or "").strip()
        action = parse_action(response)
        thought = re.search(r"Thought:(.*?)Action", response, flags=re.DOTALL)
        thought = thought.group(1).strip() if thought else response
        history.append({"role": "user", "content": f"Observation: {obs}"})
        history.append({"role": "assistant", "content": f"Thought: {thought}\n\nAction: {action}"})
        if len(history) > max_memory_length * 2 + 1:
            history = [history[0]] + history[-max_memory_length * 2:]
        if action is None:
            retry_count += 1
            if retry_count > 3:
                break
            obs = "Failed to parse action from your response, make sure you provide a valid action."
        elif last_action is not None and last_action == action:
            if repeat_action:
                trajectory.append((response, "ERROR: Repeated action"))
                return {"done": False, "answer": "", "steps": step_idx + 1,
                        "trajectory": trajectory}
            obs = "The action is the same as the last one, please provide a different action."
            repeat_action = True
        else:
            obs, done = env.step(action)
            last_action = action
            repeat_action = False
            if done:
                trajectory.append((response, obs))
                return {"done": True, "answer": action.output or "",
                        "steps": step_idx + 1, "trajectory": trajectory}
        trajectory.append((response, obs))
    return {"done": False, "answer": "", "steps": max_steps, "trajectory": trajectory}
