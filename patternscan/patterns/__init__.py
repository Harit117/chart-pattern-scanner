"""Chart-pattern modules. Importing the package registers them all."""

from patternscan.patterns import (   # noqa: F401  (import side effect = register)
    ascending_base,
    ascending_triangle,
    descending_triangle,
    symmetrical_triangle,
    falling_wedge,
    rising_wedge,
    inverse_hs,
    head_shoulders,
    cup_with_handle,
    cup_without_handle,
    double,
)
