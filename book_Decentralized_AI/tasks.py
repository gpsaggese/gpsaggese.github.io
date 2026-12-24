"""
`invoke` tasks of `book_Decentralized_AI/`.

Run from this dir or from the root of the repo:
> invoke --list
> invoke -r book_Decentralized_AI --list
"""

import class_scripts.lib_tasks_class as cslitacl

ns = cslitacl.build_namespace(
    __file__,
    [
        cslitacl.GENERAL_TASKS,
        cslitacl.LECTURES_TASKS,
    ],
)
