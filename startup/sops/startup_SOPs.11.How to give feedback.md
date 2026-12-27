# How to Give Feedback

## Checklist

### Ask for Feedback

- [ ] Create an Asana task for the review, with all its subtasks
- [ ] Keep the doing task and the review task separate, e.g., "Implement v0.3 of
      ..." and "Review v0.3 of ..."
- [ ] Create one subtask for each reviewer and assign it
- [ ] Set a deadline for the review task and for each subtask
- [ ] Put all the information (e.g., links) and the instructions in the task
- [ ] In the Feedback doc, add a tab for the item, with a subtab for each reviewer

### Give Feedback

- [ ] Write your feedback in your subtab of the Feedback doc
- [ ] Complete your subtask before the deadline

### Close the Review

- [ ] Follow up with the reviewers until all of them give feedback
- [ ] Summarize the decisions
- [ ] Take the next steps, e.g., create a task for the next version
- [ ] Close the review task

## Rules

- Who asks for feedback makes the life of the reviewers as simple as possible
- Feedback is timely and concrete
  - Say what to change, e.g., "Change this color to ..."
  - Do not write vague comments, e.g., "make it pop" or "make it better"
- The [Feedback doc](https://docs.google.com/document/d/1hNFWFb9LVxREHFetrzbMj1abhnu_Fcf3MAIR_4CdqFY/edit)
  has one level 1 tab for each item to review, with a subtab for each person
- The review task is closed only after everyone gives feedback
- The owner of the review task summarizes the decisions and takes the next steps
- To create a task, you can use the Claude skill `asana.add`, e.g.,
  `/asana.add "Create ..." --workspace <project>`
