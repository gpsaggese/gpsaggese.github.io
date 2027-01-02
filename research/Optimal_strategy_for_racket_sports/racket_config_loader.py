"""
Read a YAML file of parameters into frozen dataclasses, and reject any mistake.

The module knows nothing about racket sports: the dataclasses say which
parameters exist and their types. Only `racket_config.load_racket_config()`
calls it, so another reader can replace it without touching the rest of the
code.

Each parameter of the file has a value, a unit, and a source:
```
length_m: {value: 23.77, unit: m, source: itf2024rules}
```
The sections `units` and `sources` of the file list the allowed words.

Import as:

import research.Optimal_strategy_for_racket_sports.racket_config_loader as rosfrsrcl
"""

import dataclasses
import logging
import math
import typing
from typing import Any, Dict, List, Optional, Type, TypeVar

import helpers.hdbg as hdbg
import helpers.hio as hio
import helpers.hprint as hprint
import yaml

_LOG = logging.getLogger(__name__)

_ConfigT = TypeVar("_ConfigT")

# Sections that list the allowed units and sources, with their meaning.
_GLOSSARY_SECTIONS = ("units", "sources")
# What each parameter must have.
_PARAM_KEYS = ("value", "unit", "source")
# Metadata key of a dataclass field whose section in the file lists only what
# differs from another field, declared before it, e.g.,
# `reduced: Run = dataclasses.field(metadata={OVERRIDE_OF: "full"})`.
OVERRIDE_OF = "override_of"


# #############################################################################
# YAML
# #############################################################################


class _StrictYamlLoader(yaml.SafeLoader):
    """
    Read YAML as `yaml.SafeLoader` does, but reject a repeated key.

    `yaml.SafeLoader` silently keeps the last value of a repeated key.
    """

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> Dict[Any, Any]:
        """
        Build a mapping after checking that its keys are different.

        :param node: YAML node of the mapping
        :param deep: whether to build the nested objects right away
        :return: the mapping
        """
        keys = [key_node.value for key_node, _ in node.value]
        repeated = sorted({key for key in keys if keys.count(key) > 1})
        hdbg.dassert_eq(
            repeated,
            [],
            "Repeated keys in the mapping at line %s",
            node.start_mark.line + 1,
        )
        mapping: Dict[Any, Any] = super().construct_mapping(node, deep=deep)
        return mapping


# #############################################################################
# Checks
# #############################################################################


def _dassert_keys(
    node: Any, path: str, required: List[str], optional: List[str]
) -> None:
    """
    Check that a node is a mapping with the expected keys.

    :param node: node of the file
    :param path: where the node is, e.g., "sports.Tennis.court"
    :param required: keys that must be there
    :param optional: keys that can be there
    """
    hdbg.dassert_isinstance(node, dict, "'%s' must have keys", path)
    unknown = [key for key in node if key not in required + optional]
    hdbg.dassert_eq(unknown, [], "Unknown keys in '%s'", path)
    missing = [key for key in required if key not in node]
    hdbg.dassert_eq(missing, [], "Missing keys in '%s'", path)


def _check_value(value: Any, hint: Any, path: str) -> Any:
    """
    Check the type of a value, with no conversion between numbers.

    `5` is not a float and `true` is not an integer, so the type of a number in
    the code is the one written in the file.

    :param value: value from the file
    :param hint: type of the dataclass field, e.g., `float` or
        `Tuple[float, ...]`
    :param path: where the value is, e.g., "sports.Tennis.court.length_m"
    :return: the value, where a list becomes a tuple, which cannot change
    """
    if typing.get_origin(hint) is tuple:
        hdbg.dassert_isinstance(value, list, "'%s' must be a list", path)
        item_hint = typing.get_args(hint)[0]
        value = tuple(_check_value(item, item_hint, path) for item in value)
    else:
        hdbg.dassert_eq(
            type(value).__name__,
            hint.__name__,
            "Wrong type in '%s': value=%s",
            path,
            value,
        )
        if hint is float:
            hdbg.dassert(
                math.isfinite(value), "'%s' must be finite: %s", path, value
            )
    return value


# #############################################################################
# Dataclasses
# #############################################################################


def _read_param(
    node: Any, hint: Any, path: str, glossary: Dict[str, Dict[str, str]]
) -> Any:
    """
    Read one parameter: check its unit, its source, and its type.

    :param node: node of the file, with a value, a unit, and a source
    :param hint: type of the dataclass field
    :param path: where the node is, e.g., "sports.Tennis.court.length_m"
    :param glossary: allowed units and sources
    :return: the value
    """
    _dassert_keys(node, path, list(_PARAM_KEYS), [])
    hdbg.dassert_in(
        node["unit"], glossary["units"], "Unknown unit in '%s'", path
    )
    hdbg.dassert_in(
        node["source"], glossary["sources"], "Unknown source in '%s'", path
    )
    # An optional parameter can be left out, but it cannot be empty.
    if typing.get_origin(hint) is typing.Union:
        hint = typing.get_args(hint)[0]
    value = _check_value(node["value"], hint, path)
    return value


def _is_named_group(hint: Any) -> bool:
    """
    Check if a type is a tuple of dataclasses, one per name in the file.

    :param hint: type of a dataclass field
    :return: True for, e.g., `Tuple[SportConfig, ...]`
    """
    is_group = typing.get_origin(hint) is tuple and dataclasses.is_dataclass(
        typing.get_args(hint)[0]
    )
    return is_group


def _build_dataclass(
    config_class: Any,
    node: Any,
    path: str,
    glossary: Dict[str, Dict[str, str]],
    *,
    name: Optional[str] = None,
    base: Optional[Any] = None,
) -> Any:
    """
    Build a dataclass from a node of the file.

    - A dataclass field is a mapping with the keys of that dataclass
    - A tuple of dataclasses is a mapping from the `name` of each one to its
      other fields
    - Any other field is a parameter, with a value, a unit, and a source

    :param config_class: dataclass to build
    :param node: node of the file
    :param path: where the node is, e.g., "sports.Tennis"
    :param glossary: allowed units and sources
    :param name: value of the field `name` for a member of a named group
    :param base: object that gives the fields that are not in the file, for a
        field with the metadata `OVERRIDE_OF`
    :return: the dataclass
    """
    _LOG.debug(hprint.to_str("config_class path name"))
    values: Dict[str, Any] = {} if name is None else {"name": name}
    fields = [
        field
        for field in dataclasses.fields(config_class)
        if field.name not in values
    ]
    # A field with a default can be left out, and so can every field of a
    # section that lists only what differs.
    optional = [
        field.name
        for field in fields
        if base is not None or field.default is not dataclasses.MISSING
    ]
    required = [field.name for field in fields if field.name not in optional]
    _dassert_keys(node, path, required, optional)
    hints = typing.get_type_hints(config_class)
    for field in fields:
        field_base = None if base is None else getattr(base, field.name)
        if field.name not in node:
            if base is not None:
                values[field.name] = field_base
            continue
        hint = hints[field.name]
        field_node = node[field.name]
        field_path = f"{path}.{field.name}" if path else field.name
        if OVERRIDE_OF in field.metadata:
            field_base = values[field.metadata[OVERRIDE_OF]]
        if dataclasses.is_dataclass(hint):
            values[field.name] = _build_dataclass(
                hint,
                field_node,
                field_path,
                glossary,
                base=field_base,
            )
        elif _is_named_group(hint):
            # The names in the file are the whole group, also in a section that
            # lists only what differs.
            hdbg.dassert_isinstance(
                field_node, dict, "'%s' must have keys", field_path
            )
            item_class = typing.get_args(hint)[0]
            values[field.name] = tuple(
                _build_dataclass(
                    item_class,
                    item_node,
                    f"{field_path}.{item_name}",
                    glossary,
                    name=_check_value(item_name, str, field_path),
                )
                for item_name, item_node in field_node.items()
            )
        else:
            values[field.name] = _read_param(
                field_node, hint, field_path, glossary
            )
    config = config_class(**values)
    return config


# #############################################################################
# Loader
# #############################################################################


def _read_glossary(data: Any) -> Dict[str, Dict[str, str]]:
    """
    Read the allowed units and sources, each with its meaning.

    :param data: content of the file
    :return: meaning per word, per section
    """
    hdbg.dassert_isinstance(data, dict, "The file must have keys")
    glossary = {}
    for section in _GLOSSARY_SECTIONS:
        hdbg.dassert_in(section, data, "Missing section in the file")
        words = data[section]
        hdbg.dassert_isinstance(words, dict, "'%s' must have keys", section)
        for word, meaning in words.items():
            _check_value(word, str, section)
            _check_value(meaning, str, f"{section}.{word}")
            hdbg.dassert_ne(
                meaning.strip(), "", "'%s.%s' has no meaning", section, word
            )
        glossary[section] = words
    return glossary


def load_config(file_name: str, config_class: Type[_ConfigT]) -> _ConfigT:
    """
    Read a YAML file into a frozen dataclass, and check all of it.

    :param file_name: path of the YAML file
    :param config_class: frozen dataclass with the fields of the file, e.g.,
        `racket_config.RacketConfig`
    :return: the configuration
    """
    _LOG.debug(hprint.to_str("file_name config_class"))
    text = hio.from_file(file_name)
    # The loader is a `yaml.SafeLoader`, so the file cannot run code.
    data = yaml.load(text, Loader=_StrictYamlLoader)
    glossary = _read_glossary(data)
    params = {
        key: node for key, node in data.items() if key not in _GLOSSARY_SECTIONS
    }
    config: _ConfigT = _build_dataclass(config_class, params, "", glossary)
    return config
