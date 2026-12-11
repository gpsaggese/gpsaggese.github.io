# DATA605 Fall 2026: Learn igraph in 60 Minutes
- author: ghuang13
- date: 2026-12-10
- description: true
- categories: Tutorial
- draft: false

---

## Project Summary

This project is a tutorial of igraph, a popular Python package used to create and analyze network graphs. Using a fake scenario, we'll use real-life data combined with igraph functions to lead us to an solution. Requirements:

* Data: Enron Email Dataset
  * Source: Carnegie Mellon University
  * URL: https://www.cs.cmu.edu/~enron/
  * Data Contains: Email communications between Enron employees, which can be transformed into a social network.
  * Access Requirements: Free to download without authentication.

* The ability to run Docker on your computer.

##### Go here for the documentation on the actual python package: https://python.igraph.org/en/main/
---

## Our Simulated Scenario

The CEO of Enron has noticed that their long-time competitor, N-Ron,  recently won contracts out from right under her nose!

The CEO is suspicious that there is a mole inside her company providing her competitor with company secrets. She has ordered the HR, IT, and Data Science teams to figure out who the mole is.

HR provided a list of employees reported for suspicious behavior. IT pulled back the email inboxes of those employees for a closer look into their communications.

Now, it is up to you, the new data science intern, to continue their work.

The CEO wants to know- based on their email communications, who are the most plausible moles?

### The project includes:

- loading and cleaning a real dataset
- exploring the dataset through basic EDA
- building directed and undirected network graphs
- analyzing nodes and edges in our graphs

---

#### 1) Start in a Docker Container
see top of docker_scripts.README.md

#### 2) Upload Data into your Docker Container

#### 3) Start coding! 
In igraph.example.ipynb
