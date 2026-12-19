#!/usr/bin/env python

"""
Find and print the path to a lecture file.

This script finds exactly one lecture file matching the pattern:
{DIR}/lectures_source/Lesson{LESSON}*

# Usage Example

- Find the lecture file for lesson 01.1 in the data605 course:
> get_lecture_file.py -i data605/01.1

- Find the lecture file for lesson 13.01 of the AI Software Engineering book:
> get_lecture_file.py -i book_AI_Software_Engineering/13.01

- Find the lecture files of multiple lessons:
> get_lecture_file.py --files "msml610/02.3 msml610/02.4"

Import as:

import class_scripts.get_lecture_file as clgelifi
"""

import argparse
import logging

import helpers.hdbg as hdbg
import helpers.hparser as hparser

import class_scripts.common_utils as csccouti

_LOG = logging.getLogger(__name__)

# #############################################################################


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    csccouti.add_lesson_spec_args(parser)
    hparser.add_verbosity_arg(parser)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=False)
    for input_spec in csccouti.get_lesson_specs(args):
        # Find the lecture file and print its path.
        lecture_file = csccouti.find_lecture_file_from_spec(input_spec)
        _LOG.info("Lecture file: %s", lecture_file)


if __name__ == "__main__":
    _main(_parse())
