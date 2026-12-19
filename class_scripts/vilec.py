#!/usr/bin/env python

"""
Open the source file of one or more lectures in `vi`.

The lectures are selected like in `gen_slides.py`, i.e., with the
specification `{DIR}/{LESSON}` or with the path of the lecture source file.
All the files are opened in a single `vi` session.

# Usage Example

- Open the lecture 13.01 of the AI Software Engineering book:
> vilec.py -i book_AI_Software_Engineering/13.01

- Open the lecture 08.1 of msml610 by specifying its source file:
> vilec.py -i msml610/lectures_source/Lesson08.1-Causal_AI_intro.smd

- Open multiple lectures in one `vi` session:
> vilec.py --files "msml610/08.1 msml610/08.2"

- Print the command that would be executed without running it:
> vilec.py -i data605/01.1 --dry_run

Import as:

import class_scripts.vilec as clvilec
"""

import argparse
import logging
import shlex
import subprocess
from typing import List

import helpers.hdbg as hdbg
import helpers.hparser as hparser

import class_scripts.common_utils as csccouti

_LOG = logging.getLogger(__name__)

_EDITOR = "vi"

# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    csccouti.add_lesson_spec_args(parser)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the command that would be executed without running it",
    )
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    input_specs = csccouti.get_lesson_specs(args)
    lecture_files: List[str] = [
        str(csccouti.find_lecture_file_from_spec(input_spec))
        for input_spec in input_specs
    ]
    cmd = [_EDITOR] + lecture_files
    if args.dry_run:
        _LOG.warning("[DRY_RUN] Would run: %s", shlex.join(cmd))
        return
    _LOG.info("> %s", shlex.join(cmd))
    # `vi` is interactive and needs the terminal, so it can't go through
    # `hsystem.system()`, which captures the output of the command.
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    _main(_parse())
