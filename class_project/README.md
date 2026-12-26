# Class Project Guidelines

- The goal of the class project for both `DATA605` and `MSML610` is to learn a
  cutting-edge modern technology and develop a small example using it
- There are two types of projects:
  1. Research projects
  2. Tutorials

## Research Projects

- Explore an open research question
- Teams of at most 3 students
- Examples of past projects are in:
  - `research/ideas/README.md`
  - `research/ideas/*.md`
- The final submission is a paper and a blog
- Well done projects lead to a publication, but these are the most challenging class
  projects

## Tutorials "Learn X in 60 Minutes"

- Learn a technology and build a system using that specific technology
  - The result of each project is a "tutorial" that can teach a curious computer
    scientist a new technology in 60 minutes
- Individual or teams of at most 3 students
- Examples are in:
  - `class_project/project_descriptions/DATA605`
  - `class_project/project_descriptions/MSML610`
  - `tutorials/all_projects.md`
- Each tutorial is similar in spirit to the tutorials for various technologies we
  have looked at and studied in classes
  - E.g., `Git`, `Docker`, `SQL`, `Mongo`, `Airflow`, `Dask`
- The final submission is a blog that points to the tutorial
- Well done projects become blog entries and potential publications

## Selection Rules

- The project is done by a single student or a group of students
  - Students should not have exactly the same project
  - Groups are made of at most 3 students (`<= 3`)
  - All team members receive the same score, so choose partners carefully
- Of course, students working on different projects can discuss and help each other
- Each student or group picks one project from the sign-up sheet shared during class
  - Each project has a description in the corresponding directory
  - You can pick two backup projects
    - If there is a conflict, projects are assigned randomly based on your
      preferences
- The goal of the project is to get your hands dirty and figure things out
  - Often solving problems is about trying different approaches until one works
  - Make sure you understand the tool and what your code is doing
  - Search engines and AI tools are helpful, but don't abuse them: copy-pasting code
    is not recommended and won't benefit the learning outcomes
- We expect a project to take 6-8 full days to complete (e.g., 40 hours)
- Your project should align with your learning goals and interests
- Project selection must be finalized within 1 or 2 weeks to allow sufficient time
  for planning and execution
- Your grade will be based on the criteria in the "Grading Rubric" section below

## Paid Cloud Services

- If you choose to use a paid service (e.g., an Amazon service), you are responsible
  for the costs incurred
  - You are expected to use the services efficiently to keep them within free tier
    usage
  - To save costs/improve usage, you should make sure that the services are turned
    off/shut down when not being used

## Project Timeline

- The project schedule is described in the "Class assignment" column in the class
  schedule
- In practice, the process is:
  - Pick 3 projects
  - Finalize the project and make sure everything is clear
  - ... Work, work, work by yourself at home
  - ... Work, work, work with us in class lab
  - First checkpoint / PR of the project
  - ... Work, work, work by yourself at home
  - ... Work, work, work with us in class lab
  - Final submission

## Pre-Requisites

- Watch, star, and fork the repos
  - [`umd_classes`](https://github.com/gpsaggese/gpsaggese.github.io)
  - [`helpers`](https://github.com/causify-ai/helpers)
- Install `Docker` on your computer
  - You can use `Docker` natively on `Mac` and `Linux`
  - Use `VMware` in `Windows` or dual-boot
    - If you have problems installing it on your laptop, it is recommended to use one
      computer from `UMD` laboratories
- Check your `GitHub` issue on the
  [issues page](https://github.com/gpsaggese/gpsaggese.github.io/issues)
  - Make sure you are assigned to it
- Only `Python` should be used, along with necessary configuration files for the
  specific tools
- Unless specified by project description, everything needs to run locally without
  using cloud resources
  - E.g., instead of using an `AWS` RDS instance, install `Postgres` in your
    `Docker` container for any database requirements
- If you did not take DATA605 or you are not familiar with the basic technology we
  rely on (e.g., `Git`, `Docker`, `Jupyter`, `Python`, `bash`), take time to get
  familiar with them through the DATA605 tutorials

## Contribution to the Repo

- You will work in the same way open-source developers contribute to a project
- Each class project will need to be organized like a proper open-source project,
  including filing issues, opening PRs, and checking in code in the
  [umd_classes repository](https://github.com/gpsaggese/gpsaggese.github.io)
- (Optional) You can use some of the tooling we use for interns at Causify
  - Set up your working environment by following the instructions in the
    [document](https://github.com/causify-ai/helpers/blob/master/docs/onboarding/intern.set_up_development_on_laptop.how_to_guide.md)
- Each step of the project is delivered by committing code to the dir corresponding
  to your project and doing a `GitHub` Pull Request (PR)
  - You should commit regularly and not just once at the end
  - We will specifically do reviews of intermediate results of the project and give
    you some feedback on what to improve (adopting `Agile` methodology)

### Project Tag Naming Convention

- Your project tag should follow this format:
  `{Class}_{Term}{Year}_{project_title_without_spaces}`
  - `{Term}` is `Spring` or `Fall`
  - Example: if your project title is **"Redis cache to fetch user profiles"** for
    DATA605 Spring 2026, your project tag will be:
    `DATA605_Spring2026_Redis_cache_to_fetch_user_profiles`

### Create a GitHub Issue for Your Project

- Create a **GitHub issue** with your **project tag** as the title
  - Example: `DATA605_Spring2026_Redis_cache_to_fetch_user_profiles`
- Copy/paste the project description and add a link to the document with project
  specs
  - E.g.,
    [`ActiveCampaign_Project_Description.md`](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/class_project/project_descriptions/DATA605/ActiveCampaign_Project_Description.md)
- Assign the GitHub issue to yourself (if you have permissions) or tag the issue with
  the individuals working on the project
  - E.g., `Author: @gpsaggese`
  - This issue will be used for project-related discussions

### Create a Local Branch to Work in

- Fork the repo, clone your fork into `$HOME/src/umd_classes1`, and sync it with
  upstream, following
  [`research_policies/fork_and_pr.how_to_guide.md`](../research_policies/fork_and_pr.how_to_guide.md)
- Create a new branch in your fork, named `UmdTask{issue_number}_{project_tag}`
  - Example: If your issue number is `#645`, your branch name should be:
    `UmdTask645_DATA605_Spring2026_Redis_cache_to_fetch_user_profiles`
- Steps to create the branch:

  ```bash
  > cd $HOME/src/umd_classes1
  > git checkout master
  > git checkout -b UmdTask645_DATA605_Spring2026_Redis_cache_to_fetch_user_profiles
  ```

### Add Files Only in Your Project Directory

- Add your project files under the following directory:
  `{GIT_ROOT}/class_project/{course_code}/{Term}{Year}/projects/{branch_name}`
  - Note: `{course_code}` is lowercase (e.g., `data605`, `msml610`), unlike the
    uppercase `{Class}` used in the project tag
  - Example for DATA605 Spring 2026:
    `~/src/umd_classes1/class_project/data605/Spring2026/projects/UmdTask645_DATA605_Spring2026_Redis_cache_to_fetch_user_profiles`
- **Important**: You should add files only under your project directory!
- Follow the instructions (carefully!) in
  `class_project/project_template/docker_scripts.README.md`
- Use the same `Dockerfile` and `requirements.txt` as the project template
  - If the notebook needs one or a few extra packages, install them with
    `!pip install -q pkg==x.y.z` in the notebook
  - Change `requirements.txt` only when the dependencies are hard to maintain
    (e.g., packages that depend on each other)
  - See "Python Dependencies Policy" in
    `class_project/project_template/docker_scripts.README.md`
- Start working on the files

### Create a Pull Request (PR)

- Always create a **Pull Request (PR)** from your branch
- Name the PR the same as your project branch and reference the issue number your
  branch is based on
- Add your TAs and `@gpsaggese` as reviewers
- Assign the PR to yourself
- You should **not** be able to push directly to the `master` branch: only push
  commits to **your project branch**
- When making progress during the semester (e.g., when a PR is merged), use
  incremental branch names by appending `_1`, `_2` to your branch name, etc
  - Example:
    - `UmdTask645_DATA605_Spring2026_Redis_cache_to_fetch_user_profiles_1`
    - `UmdTask645_DATA605_Spring2026_Redis_cache_to_fetch_user_profiles_2`

### Video Recording Guidelines

- The final project requires students to submit a video recording of their project
  - The goal is to learn how to present your work in a professional manner, which
    will be extremely important in your career
- Video duration:
  - Minimum: 10 minutes
  - Maximum: 20 minutes
- Submission method:
  - Upload the video to the Google Drive folder of your course:
    - DATA605:
      [DATA605 class project folder](https://drive.google.com/drive/folders/1qaQJTSOubRdZd7r_Eq1X6X05Su1E1ixp)
    - MSML610:
      [MSML610 class project folder](https://drive.google.com/drive/folders/1TCgFt1qETfd0eDW4PITIXaHfMYvNwHG6)
- For other questions, check the
  [FAQs](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research_policies/FAQ.md)
- Required video structure, for both research projects and tutorials:
  - Step 1: Introduction
    - Name, UID, project title, and project type (research project or tutorial)
    - Research project: state the research question
    - Tutorial: name the technology
  - Step 2: Showcase all files in the PR and confirm naming conventions
  - Step 3: Execute the `Docker` image and show the successful execution message
    - If there was a problem with `Docker`, explain what it was and how you
      worked around it
  - Step 4: Open the Jupyter notebook or the main script of your project
  - Steps 1 to 4 combined should take approximately 1 to 2 minutes
  - Step 5: Full project walkthrough
    - Run the code and explain clearly what each cell or step does
    - Research project:
      - Explain the approach and the experiments
      - If an experiment takes too long to run, show its saved results
    - Tutorial:
      - Run every required code cell
      - Demonstrate functionality and correctness of the technology
    - Students should spend the majority of time here
  - Step 6: Discuss results
    - Interpret the outputs and explain what the results mean
    - Research project:
      - Explain how the results answer the research question
      - Discuss the limitations
    - Tutorial: describe how the chosen technology helped address the problem
      statement
  - Step 7: Documentation review
    - Show how the documentation is organized
    - Research project: show the paper and the blog
    - Tutorial: show the tutorial documentation and the blog
    - Explain how a non-technical reader can understand the project using the
      documentation
    - Highlight completeness and clarity

## Final Submission

- The deadline for Fall 2026 is Friday, December 18, 2026, at 11:59 PM ET, for
  both DATA605 and MSML610
- If you need extra time, send us an email (with the TAs in cc) so we can track
  the submissions
- Check your work against the [grading rubric](#grading-rubric) before you submit

### Deliverables

- Tutorial: the blog (plus code and video)
- Research project: the paper and the blog (plus code and video)

| Deliverable | Research projects | Tutorials |
| :---------- | :---------------- | :-------- |
| Code        | Yes               | Yes       |
| Paper       | Yes               | No        |
| Blog        | Yes               | Yes       |
| Video       | Yes               | Yes       |

### Code

- Check in all your code in your
  [project directory](#add-files-only-in-your-project-directory)
- Deliver the code with a [Pull Request](#create-a-pull-request-pr)
- Do not check in large files, such as input data, model weights, and outputs
  - If you want, save them in the
    [Research_Class_Projects Google Drive folder](https://drive.google.com/drive/folders/1f919-48iv0WvT7kufXewNG7-OvqR-XFv)
    and add the link to your README

### Paper (Research Projects Only)

- Follow the
  [`paper.write_draft` skill](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/paper.write_draft/SKILL.md)
  and the
  [paper rules](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/paper.rules.md)
- Use the format of the
  [paper template](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/papers/template)
- Write the paper in LaTeX, in a `paper` directory inside your project directory
  - E.g.,
    `class_project/{course_code}/{Term}{Year}/projects/{branch_name}/paper/paper.tex`
- Do not invent content: every claim and number must come from your work or from a
  reference that you checked

### Blog

- Follow the
  [blog rules](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/blog.rules.md)
- Start from the
  [blog template](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/website/docs/blog/posts/draft.blog_template.md)
- Save the blog in your project directory
- Tutorial: the blog is only a pointer to the actual tutorial
  - Give a short description of the technology and link to the tutorial files
  - Do not repeat the content of the tutorial
  - E.g.,
    [BambooAI in 60 Minutes](https://gpsaggese.github.io/blog/bambooai-in-60-minutes/)
- Research project: the blog is a summary of the high-level results of the paper
  - Write it in a short form
  - E.g., the Google Research post on the "Attention Is All You Need" paper:
    [Transformer: A Novel Neural Network Architecture](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/)

### Video

- Follow the [video recording guidelines](#video-recording-guidelines)

## Examples of a Class Project

- The layout of each project should follow these reference examples in the
  `umd_classes` repository:
  - [`tutorials/Autogen`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/tutorials/Autogen)
    - Contains: `docker_build.sh`, `autogen.API.ipynb`, `autogen.example.ipynb`,
      `autogen_utils.py`
    - Study this first for the recommended directory layout
  - [`tutorials/TensorFlow`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/tutorials/TensorFlow)
  - [`class_project/project_template`](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/project_template)
    - The canonical starting point template for new projects
    - Contains blank `template.API.ipynb` and `template.example.ipynb` notebooks
    - Use this as a foundation for your project structure

- If you see any problem in the tutorials (code or video), please send an email to
  the instructor with your TAs in cc
- To make this more interesting, there might be (or maybe not!) some mistakes on
  purpose in the examples: see if you find them!

## Grading Rubric

- **All deliverables delivered (10 points)**
  - Are all required components submitted, including code, documentation, and any
    other specified materials
  - Does everything follow the project's standard structure and formatting guidelines
  - Is the submission complete enough for someone else to evaluate or run without
    requesting extra files or explanations
- **Working Docker (5 points)**
  - Does the `Docker` container build without errors, following the provided
    instructions
  - Does the project run successfully inside the container and behave as expected
  - Are all necessary environment configurations, ports, and dependencies correctly
    set
- **Documentation quality (5 points)**
  - Does the documentation clearly explain how to set up, run, and understand the
    project
  - Is it well-written, free from major grammar or formatting issues, and easy to
    follow
  - Does it include all required sections such as installation steps, usage examples,
    API descriptions, or architectural decisions
  - Does it adhere to the formatting and organizational guidelines we provided
- **Actual project complexity (5 points)**
  - How much depth and effort does the project demonstrate beyond the initial
    suggested scope
  - Did the student add significant features, handle edge cases, or show creative
    problem-solving
  - Is the architecture or technical implementation non-trivial or particularly
    well-considered
- **Code quality (5 points)**
  - Is the code clean, modular, and easy to understand
  - Are comments and docstrings used appropriately to explain non-obvious logic
  - Is the overall structure of the codebase sensible and maintainable
  - Does it follow consistent style conventions (e.g., `PEP 8` or another relevant
    standard)
- **PR quality (5 points)**
  - Was the pull request (PR) well-organized, with meaningful commit messages and a
    clear description
  - Did the student follow good GitHub practices, such as linking issues, keeping PRs
    scoped, and avoiding unnecessary noise
  - Was the PR free of obvious clutter like unrelated test code or temporary debug
    statements
- **Depth and understanding (5 points)**
  - Does the student show a solid understanding of the tools and techniques they used
  - Do the design decisions reflect thoughtful trade-offs and justification, rather
    than blindly following tutorials
  - Is there evidence that the student could explain and defend their implementation
    in a review
- **Late submission (-5 points)**
  - Was the submission turned in after the deadline without an approved extension
- **Incomplete work (-5 points)**
  - Are there major parts of the project that are missing or obviously broken
  - Does the submission fail to meet critical functional or structural expectations
  - Are there signs that the project was rushed or left unfinished

## After the Class

- After the submission, we will see if there is a way to publish your research in
  the appropriate venues
- If you want to continue to work on your project, send an email to
  `gsaggese@umd.edu` to receive the instructions for DATA699
- If you did a good job, you can apply to join the research team
  - Read
    [how to join](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research_policies/how_to_join_the_research_team.md)
  - Send an email to the instructor
