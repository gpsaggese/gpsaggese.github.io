---
title: "TinyDB in 60 Minutes"
draft: False
authors:
  - aggravateexe
  - gpsaggese
date: 2026-12-18
categories:
  - Databases
  - Data Science
  - Python
---

TL;DR: I compared the performance of TinyDB to SQLite by timing the amount of time it takes to get the weekly sum of transaction values for purchases/sales of shares per issuer.


# What is TinyDB
TinyDB is a light-weight document-oriented database that was written with the purpose of being a small, yet simple API for data storage. TinyDB supports writing documents in a JSON format natively as well as working within the memory of your computer temporarily. TinyDB is a locally ran database and does not require an external server for database communication. This allows you to play around with data within the comfort of your own computer without any complicated setup.

# What the Tutorial Covers
In this tutorial, you will learn how to do the following with TinyDB within 60 minutes:
* Creating/Loading a TinyDB database.
* Making a TinyDB database load idempotent.
* Querying a TinyDB database through all the available methods provided by TinyDB.
* Aggregating a TinyDB database.
* Testing the performance of queries/aggregations between different storage types of TinyDB, and how they compare to SQLite.

Throughout each of these sections, we'll be using the 2024-Q1 U.S. Exchange Commission Insider Transactions dataset involving Forms 3, 4, and 5.

# Remarks
While TinyDB isn't a very powerful database for complex data usage, I do believe it can be used as a stepping stone for individuals trying to learn how to use a database before jumping into databases such as SQL and MongoDB.

# References
* [TinyDB Documentation](https://tinydb.readthedocs.io/en/latest/usage.html)
* U.S. Securities and Exchange Commission. (2024) *Insider Transactions Data Sets: 2024 Q1* (Forms 3, 4, and 5) [Data set]. <br>https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets

# Tutorial Content
* [`README.md`](README.md): A markdown file overviewing how to set up and run the project.
* [`tinydb.API.ipynb`](tinydb.API.ipynb): A tutorial on how to use the TinyDB API.
* [`tinydb.API.ipynb`](tinydb.API.ipynb): A Comparison between TinyDB and SQLite focused on query/aggregation performance.
* [`tinydb_utils.py`](tinydb_utils.py): A utility module holding functions used to throughout the notebooks.