---
title: "Snorkel Project README"
authors:
  - Izzy Yizar (ayizar)
date: 2026-12-17
description: 
categories:
---
# DATA605 Snorkel Final Project

Author: Izzy Yizar (ayizar)

UID: 116059732

## Docker Server and JupyterLab Launch Instructions
The **snorkel_utils.py**, **snorkel.api.ipynb**, and **snorkel.example.ipynb** files are located within [UmdTask1039_DATA605_Snorkel_Project/notebooks](../UmdTask1039_DATA605_Snorkel_Project/notebooks/)

From the UmdTask1039_DATA605_Snorkel_Project repository, the Docker image can be created with the following command:

```console
docker build -t snorkel-jupyter-project:latest .
```

To run the image once it is built, use this command:

```console
docker run -p 8888:8888 -v $(pwd)/notebooks:/home/jovyan/work snorkel-jupyter-project:latest
```
The notebooks for the Snorkel experiments can then be run inside of JupyterLab.

To exit the server safely, select the File-Shut Down command.


## TeX Paper Instructions
The **paper.tex** and **references.bib** files are located within [UmdTask1039_DATA605_Snorkel_Project/paper](../UmdTask1039_DATA605_Snorkel_Project/paper/)

Install rubber, if it is not already installed:
```console
sudo apt-get install rubber
```

To create the **paper.pdf** file, run:
```console
cd paper ;
make -f Makefile
```

## Snorkel Markdown Blog
The **snorkel.blog.md** markdown file is located within [UmdTask1039_DATA605_Snorkel_Project/blog](../UmdTask1039_DATA605_Snorkel_Project/blog/)