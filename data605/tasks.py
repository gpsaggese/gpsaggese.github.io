"""
`invoke` tasks of `data605/`.

Run from this dir or from the root of the repo:
> invoke --list
> invoke -r data605 --list
"""

import class_scripts.lib_tasks_class as cslitacl

ns = cslitacl.build_namespace(
    __file__,
    [
        cslitacl.GENERAL_TASKS,
        cslitacl.LECTURES_TASKS,
        cslitacl.TUTORIALS_TASKS,
        cslitacl.JUPYTER_BOOK_TASKS,
        [cslitacl.run_class_tests],
    ],
)
