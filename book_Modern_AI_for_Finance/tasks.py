"""
`invoke` tasks of `book_Modern_AI_for_Finance/`.

Run from this dir or from the root of the repo:
> invoke --list
> invoke -r book_Modern_AI_for_Finance --list
"""

import class_scripts.lib_tasks_class as cslitacl

ns = cslitacl.build_namespace(
    __file__,
    [
        cslitacl.GENERAL_TASKS,
        cslitacl.LECTURES_TASKS,
        cslitacl.TUTORIALS_TASKS,
    ],
)
