# DoWhy Project 3: Oil Supply Shocks and Airline Returns

**Course issue:** [#1043](https://github.com/gpsaggese/gpsaggese.github.io/issues/1043)  
**Team:** Haneesh Kilaru, Anuj Kittur, and Manish Patil

This project studies how identified oil supply news shocks relate to U.S.
airline stock returns using DoWhy. The topic follows the Group 30 Fall 2026
project allocation. The analysis will state its causal assumptions, use
reproducible monthly data, and report uncertainty and robustness checks.

## Environment

Build the local course container and start Jupyter with:

```bash
DOCKER_ENGINE=docker ./docker_build.sh
DOCKER_ENGINE=docker ./docker_jupyter.sh
```

## Project files

- `dowhy_oil.API.ipynb`: synthetic example for exploring the DoWhy API.
- `dowhy_oil.example.ipynb`: inspection of the published shock series and WTI
  context data.
- `examples/synthetic_known_effect.py`: reproducible simulated example.
- `scripts/`: scripts that prepare the monthly shock and WTI context tables.
- `data/README.md`: source links, provenance, and local data instructions.

Source data and generated outputs are kept out of Git. Follow the data
instructions before running the notebooks.
