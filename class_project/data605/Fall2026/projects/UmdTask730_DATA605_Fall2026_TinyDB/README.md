# Learn TinyDB in 60 Minutes: Insider Trading Filings Store vs. SQLite
* Course: DATA605, Fall2026
* Author: Adrian Rios (@aggravateexe)
* Tool: [TinyDB](https://tinydb.readthedocs.io/en/latest/index.html), A Python API for storing data locally.
* Project Description: [`TinyDB_Project_Description.md`](../../../../project_descriptions/DATA605/TinyDB_Project_Description.md) 

# What the Project is About

This project aims to compare the performance of TinyDB between both its storage types: `JSONStorage` and `MemoryStorage`, as well as to SQLite. We run a query/aggregation trial test on the databases using the 2024-Q1 SEC Insider Transaction Datasets to aggregate the weekly sum of transactions for each issuer on both open market purchases and sales. We also conduct these tests on different database sizes for each database.

# Findings

* After conducting 50 trials for the test, I found that TinyDB using both storages had performed much worse in comparison to SQLite.

* Through each of the database size, SQLite was consistently under ~35 ms in query/aggregation time.

* As the size of the databases increased, the querying/aggregation speed for TinyDB with both storage types had jumped by hundreds of milliseconds.

* Between both storage types of TinyDB, their querying/aggregation speeds were similar even with the factor of database size. Its hard to pinpoint which storage type is better for this situation, as conducting this test numerous times have show both storage types to perform better or worse than the other.

# Limitations

* I do believe that the results for TinyDB are limited by the hardware I've used to work on this project, and that someone with better or different hardware may get different results compared to my own.

# Set Up
* Move to the project directory:
```bash
> cd class_project/data605/Fall2026/projects/UmdTask730_DATA605_Fall2026_TinyDB
```
* Build the image:
```bash
> ./docker_build.sh
```
* Start Jupyter Lab and go to http://localhost:8888 on your browser. Open the `git_root` folder and travel down the project directory.
```bash
# With parameter -p, you can change Jupyter Lab to start at a desired port.
# Make sure to reflect the port on the localhost url.
./docker_jupyter.sh -p 8888
```
* Run the notebooks in the following order:
    1. [`tinydb.API.ipynb`](tinydb.API.ipynb) (~30 minutes):
        * Tours the capabilities and limits of TinyDB through exploring storage types, querying, and aggregation.
    2. [`tinydb.example.ipynb`](tinydb.example.ipynb) (~30 minutes):
        * Compares the API querying/aggregation speed between its storage types, as well as SQLite.
    * Both notebooks can be ran independently from each other, but [`tinydb.example.ipynb`](tinydb.example.ipynb) provides less information on topics covered by [`tinydb.API.ipynb`](tinydb.API.ipynb)

* For more information about the docker scripts, see [`project_template_README`](../../../../project_template/docker_scripts.README.md)

# Files
* [`tinydb_utils.py`](tinydb_utils.py): A utility module housing helper functions used throughout the notebooks of this project.
* [`tinydb.API.ipynb`](tinydb.API.ipynb): The tutorial notebook for learning how to use TinyDB.
* [`tinydb.example.ipynb`](tinydb.example.ipynb): The project focusing on the comparison between TinyDB and SQLite when aggregating the SEC Insider Trades Datasets.
* `tinydb.API.py`, `tinydb.example.py`: Jupytext paired versions of the Python notebooks.
* `DockerFile`, `requirements.txt`, `docker_*sh`: Container setup from the class template.

# Design Decisions
* I had wrote these notebooks with the thought in mind that people may return to these notebooks and start at different topics due to some processes taking a large amount of time to compute. I tried to make each cell be able to run independently from other cells. However, there are still cells that depend on previous cells.

* I cleaned the dataset before converting it into documents to ensure that fields within the scope of the project that were recoverable would be included.  

* To make things easier in the long run, I calculated the total value of transactions and created the TRANS_TOTALVALUE in the Pandas DataFrame representation of the dataset.

* I decided to display the results of aggregation as an interactive line graph with the ability to define what ticker symbols to display. I've also added a way for randomly viewing the weekly summations grouped to a ticker symbol.

* For the query/aggregation tests, I chose to represent the results as both a bar and line graph, as well as included a summary of statistics using a Pandas DataFrame.

# References
* [TinyDB Documentation](https://tinydb.readthedocs.io/en/latest/usage.html)
* U.S. Securities and Exchange Commission. (2024) *Insider Transactions Data Sets: 2024 Q1* (Forms 3, 4, and 5) [Data set]. <br>https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets