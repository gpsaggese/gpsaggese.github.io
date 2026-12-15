# FRED Macro Briefing Crew

A CrewAI tutorial and three-agent workflow for producing reproducible macroeconomic briefings from FRED data.

## Quick Start

Build the project image:

```bash
./docker_build.sh
```

Configure the model when running the optional LLM examples:

```bash
export GEMINI_API_KEY="<your-key>"
export CREWAI_MODEL="gemini/gemini-3.5-flash-lite"
```

Launch Jupyter inside Docker:

```bash
./docker_jupyter.sh
```

Open `crewai.API.ipynb` first to learn the CrewAI API, then open `crewai.example.ipynb` for the complete FRED application.

## Documentation

- [Project description](CrewAI_Project_Description.md)
- [Docker template documentation](../../../../project_template/README.md)
- [AutoGen tutorial](../../../../../tutorials/Autogen/README.md)
