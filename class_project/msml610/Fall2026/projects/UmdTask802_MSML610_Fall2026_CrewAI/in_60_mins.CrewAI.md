---
title: "CrewAI in 60 Minutes"
draft: false
authors:
    - anoushkanand
    - upratham
    - ROYSARANYA
date: 2026-12-13
description:
categories:
    - LLM
    - AI Tools
---

TL;DR: Learn the core CrewAI abstractions and explore a complete three-agent workflow that creates reproducible macroeconomic briefings from FRED data.

<!-- more -->

## Tutorial in 30 Seconds

[CrewAI](https://www.crewai.com/) is a Python framework for building workflows
in which multiple AI agents collaborate on a shared goal. Each agent has a
specific role, goal, and set of tools. Tasks define what the agents need to
produce, while a crew coordinates how those tasks are completed.

CrewAI is useful when a problem can be divided into clear responsibilities. A
single language model can perform several steps in one prompt, but separating
those steps into agents makes the workflow easier to inspect, modify, and test.
Key CrewAI capabilities include:

- **Role-based agents**: Assign different responsibilities and goals to
  specialized agents.
- **Structured tasks**: Define the work, expected output, and relevant context
  for each step.
- **Sequential crews**: Execute tasks in a controlled order and pass results
  between agents.
- **Custom tools**: Connect agents to deterministic Python functions, APIs, and
  external data sources.
- **Flows**: Coordinate application logic and state outside a traditional crew.

This tutorial introduces these concepts through small examples and then applies
them to a complete macroeconomic briefing workflow.

## Tutorial Goals

The tutorial is designed for readers who are new to CrewAI but have basic
Python experience. Its goals are to demonstrate:

- The fundamental CrewAI API, including agents, tasks, crews, processes, custom
  tools, and flows.
- How task context allows the output of one agent to support another agent.
- How deterministic tools can keep numerical calculations outside the language
  model.
- How to organize a real-world multi-agent application into clear and auditable
  stages.
- How to compare a multi-agent workflow with a single-LLM baseline using a
  field-aware evaluation.

The notebooks disable optional LLM execution by default, allowing their
deterministic sections to run without an API key. Readers who configure a
supported model can enable the complete agent workflow.

## Official References

- [CrewAI documentation](https://docs.crewai.com/)
- [CrewAI GitHub repository](https://github.com/crewAIInc/crewAI)

## Tutorial Content

The complete tutorial is available in
[`class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI).

Start with the following files:

- [`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/README.md):
  Quick-start instructions for building the Docker image, launching Jupyter,
  and opening the notebooks.
- [`crewai.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai.API.ipynb):
  Small examples introducing the main CrewAI abstractions, a custom tool, a
  lightweight flow, and a comparison with related orchestration frameworks.
- [`crewai.API.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai.API.py):
  The Jupytext Python representation of the API notebook.
- [`crewai.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai.example.ipynb):
  A complete application that builds and evaluates a three-agent FRED
  macroeconomic briefing workflow.
- [`crewai.example.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai.example.py):
  The Jupytext Python representation of the example notebook.
- [`crewai_utils.py`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai_utils.py):
  Reusable helper functions for constructing agents, tasks, and crews.

We recommend completing the API notebook before moving to the real-world
example.

## Real-World Application

The example tutorial uses four series from the
[Federal Reserve Economic Data](https://fred.stlouisfed.org/) service: the
Consumer Price Index, unemployment rate, federal funds rate, and the spread
between 10-year and 2-year Treasury yields.

The application separates the work into three roles:

```mermaid
flowchart LR
    D[FRED data] --> R[Researcher]
    R --> A[Analyst]
    A --> W[Writer]
    W --> B[Briefing]
    B --> E[Deterministic evaluator]
```

The Researcher obtains and profiles the data, the Analyst uses deterministic
Python tools to calculate the required statistics, and the Writer converts the
results into a concise briefing. The evaluator is outside the CrewAI workflow
and checks the submitted claims against values recomputed from the saved data.
This separation keeps the arithmetic reproducible while allowing the language
model to focus on interpretation and communication.

## Evaluation Result

The tutorial compares the three-agent workflow with a single-LLM baseline over
four observation cutoffs representing pre-pandemic conditions, the pandemic
unemployment shock, high inflation, and an inverted yield curve. Each method is
evaluated on the same 12 required claims for every snapshot.

Both methods produced all 48 required claims correctly. The experiment
therefore does not show that CrewAI improved numerical accuracy over the
single-LLM baseline. Instead, the CrewAI workflow demonstrates architectural
benefits: explicit responsibilities, reusable deterministic tools, and an
auditable path from source data to final briefing.

The historical experiments truncate current FRED series at each observation
date and are not revision-aware ALFRED vintages. The evaluation measures claim
accuracy and completeness, not writing quality, latency, token usage, or cost.
These limitations are discussed in the example notebook.

## Run the Tutorial

Follow the Docker instructions in
[`README.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/README.md)
to build the environment and launch Jupyter. Open
[`crewai.API.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai.API.ipynb)
first, followed by
[`crewai.example.ipynb`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/crewai.example.ipynb).
