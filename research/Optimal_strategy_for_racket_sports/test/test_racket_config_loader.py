"""
Tests for racket_config_loader module.

Import as:

import research.Optimal_strategy_for_racket_sports.test.test_racket_config_loader as rosfrsttrcl
"""

import dataclasses
import logging
import os
from typing import Optional, Tuple

import helpers.hio as hio
import helpers.hprint as hprint
import helpers.hunit_test as hunitest

from research.Optimal_strategy_for_racket_sports import racket_config_loader

_LOG = logging.getLogger(__name__)

# A small file with every kind of field.
_YAML = hprint.dedent("""
    units:
      m: meters
      none: no unit
    sources:
      choice: our choice
      itf: rules of tennis
    length: {value: 1.5, unit: m, source: itf}
    names: {value: [a, b], unit: none, source: choice}
    sports:
      Tennis:
        n_x: {value: 10, unit: none, source: choice}
      Pickleball:
        n_x: {value: 9, unit: none, source: choice}
        label: {value: kitchen, unit: none, source: choice}
    full:
      n_runs: {value: 500, unit: none, source: choice}
      ks: {value: [0.5, 2.0], unit: none, source: choice}
    reduced:
      n_runs: {value: 30, unit: none, source: choice}
    """)


@dataclasses.dataclass(frozen=True)
class _Sport:
    """
    Member of a named group, with a field that can be left out.
    """

    name: str
    n_x: int
    label: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class _Run:
    """
    Section with a full and a reduced version.
    """

    n_runs: int
    ks: Tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class _Config:
    """
    The fields of `_YAML`.
    """

    length: float
    names: Tuple[str, ...]
    sports: Tuple[_Sport, ...]
    full: _Run
    reduced: _Run = dataclasses.field(
        metadata={racket_config_loader.OVERRIDE_OF: "full"}
    )


# #############################################################################
# Test_load_config1
# #############################################################################


class Test_load_config1(hunitest.TestCase):
    """
    Test `load_config()` on a correct file.
    """

    def helper(self) -> _Config:
        """
        Test helper that loads `_YAML`.

        :return: the configuration
        """
        file_name = os.path.join(self.get_scratch_space(), "config.yaml")
        hio.to_file(file_name, _YAML)
        config: _Config = racket_config_loader.load_config(file_name, _Config)
        return config

    def test1(self) -> None:
        """
        Test that the names, the optional field, and the reduced run are right.
        """
        # Prepare outputs.
        expected = _Config(
            length=1.5,
            names=("a", "b"),
            sports=(_Sport("Tennis", 10), _Sport("Pickleball", 9, "kitchen")),
            full=_Run(500, (0.5, 2.0)),
            reduced=_Run(30, (0.5, 2.0)),
        )
        # Run test.
        actual = self.helper()
        # Check outputs.
        self.assert_equal(str(actual), str(expected))

    def test2(self) -> None:
        """
        Test that nothing in the configuration can change.
        """
        # Run test.
        config = self.helper()
        # Check outputs.
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.full.n_runs = 1  # type: ignore[misc]
        # Only tuples of values that cannot change have a hash.
        self.assertIsInstance(hash(config), int)


# #############################################################################
# Test_load_config2
# #############################################################################


class Test_load_config2(hunitest.TestCase):
    """
    Test that `load_config()` rejects a file with a mistake.
    """

    def helper(self, old: str, new: str, expected: str) -> None:
        """
        Test helper that puts a mistake in `_YAML` and checks the error.

        :param old: text of `_YAML` to replace, which is there exactly once
        :param new: text with the mistake
        :param expected: part of the error message, which says where it is
        """
        # Prepare inputs.
        self.assertEqual(_YAML.count(old), 1)
        file_name = os.path.join(self.get_scratch_space(), "config.yaml")
        hio.to_file(file_name, _YAML.replace(old, new))
        # Run test.
        with self.assertRaises(AssertionError) as cm:
            racket_config_loader.load_config(file_name, _Config)
        # Check outputs.
        self.assertIn(expected, str(cm.exception))

    def test1(self) -> None:
        """
        Test an unknown key, at the top and in a section.
        """
        param = "{value: 1.5, unit: m, source: itf}"
        self.helper("names:", f"lenght: {param}\nnames:", "Unknown keys in ''")
        self.helper("    label:", "    lable:", "Unknown keys in 'sports.Pick")

    def test2(self) -> None:
        """
        Test an unknown key in a section that lists only what differs.
        """
        self.helper(
            "n_runs: {value: 30,",
            "n_run: {value: 30,",
            "Unknown keys in 'reduced'",
        )

    def test3(self) -> None:
        """
        Test a missing key: a parameter, and a whole section.
        """
        self.helper(
            "  ks: {value: [0.5, 2.0], unit: none, source: choice}\n",
            "",
            "Missing keys in 'full'",
        )
        i = _YAML.index("reduced:")
        self.helper(_YAML[i:], "", "Missing keys in ''")

    def test4(self) -> None:
        """
        Test a repeated key: a parameter, a name, and a part of a parameter.
        """
        param = "length: {value: 1.5, unit: m, source: itf}"
        self.helper(param, f"{param}\n{param}", "Repeated keys")
        self.helper("  Pickleball:", "  Tennis:", "Repeated keys")
        self.helper("value: 1.5,", "value: 1.5, value: 1.6,", "Repeated keys")

    def test5(self) -> None:
        """
        Test a wrong type of number, with no conversion.
        """
        expected = "Wrong type in 'length'"
        self.helper("value: 1.5,", "value: 1,", expected)
        self.helper("value: 1.5,", "value: fast,", expected)
        # YAML 1.1 reads `1e-6` as a string.
        self.helper("value: 1.5,", "value: 1e-6,", expected)
        expected = "Wrong type in 'full.n_runs'"
        self.helper("value: 500,", "value: 500.0,", expected)
        self.helper("value: 500,", "value: true,", expected)
        self.helper("value: 500,", "value: ,", expected)

    def test6(self) -> None:
        """
        Test a wrong type of a list, and of an item of a list.
        """
        self.helper("[0.5, 2.0]", "0.5", "'full.ks' must be a list")
        self.helper("[0.5, 2.0]", "[0.5, 2]", "Wrong type in 'full.ks'")
        self.helper("[a, b]", "[a, no]", "Wrong type in 'names'")

    def test7(self) -> None:
        """
        Test a number that is not finite.
        """
        self.helper("value: 1.5,", "value: .nan,", "'length' must be finite")
        self.helper("value: 1.5,", "value: .inf,", "'length' must be finite")

    def test8(self) -> None:
        """
        Test a parameter with no value, no unit, or no source.
        """
        expected = "Missing keys in 'length'"
        self.helper("value: 1.5, ", "", expected)
        self.helper(" unit: m,", "", expected)
        self.helper(", source: itf}", "}", expected)
        # A number on its own has none of them.
        self.helper(
            "{value: 1.5, unit: m, source: itf}", "1.5", "'length' must have"
        )

    def test9(self) -> None:
        """
        Test a unit and a source that are not in the lists of the file.
        """
        self.helper("unit: m,", "unit: feet,", "Unknown unit in 'length'")
        self.helper("unit: m,", "unit: ,", "Unknown unit in 'length'")
        self.helper(
            "source: itf}", "source: book}", "Unknown source in 'length'"
        )

    def test10(self) -> None:
        """
        Test a list of sources that is missing, or that explains nothing.
        """
        self.helper("sources:", "source_list:", "Missing section")
        self.helper("itf: rules of tennis", 'itf: " "', "has no meaning")
