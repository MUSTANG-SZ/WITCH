"""
Data classes for describing models in a structured way.
"""

from dataclasses import dataclass
from typing import Self

import jax
import numpy as np
from jax.tree_util import register_pytree_node_class
from typing_extensions import Self

from ..structure import STRUCT_N_PAR


@register_pytree_node_class
@dataclass
class Parameter:
    """
    Dataclass to represent a single parameter of a model.

    Attributes
    ----------
    name : str
        The name of the parameter.
        This is used only for display purposes.
    fit : jax.Array
        Should be array with length `Model.n_rounds`.
        `fit[i]` is True if we want to fit this parameter in the `i`'th round.
    val : float
        The value of the parameter.
    err : float
        The error on the parameter value.
    prior : tuple[float, float]
        The prior on this parameter.
        Should be the tuple `(lower_bound, upper_bound)`.
    """

    name: str
    fit: tuple[bool, ...]  # 1d bool array
    val: jax.Array  # Scalar float array
    err: jax.Array  # Scalar float array
    prior: jax.Array  # 2 element float array

    @property
    def fit_ever(self) -> bool:  # jax.Array:
        """
        Check if this parameter is set to ever be fit.

        Returns
        -------
        fit_ever : jax.Array
            Single element jax boolean array.
            True if this parameter is ever fit.
        """
        return np.any(self.fit).item()

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, tuple]:
        children = (self.val, self.err, self.prior)
        aux_data = (self.name, self.fit)

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        name, fit = aux_data
        return cls(name, fit, *children)


@register_pytree_node_class
@dataclass
class Structure:
    """
    Dataclass to represent a structure within the model.

    Attributes
    ----------
    name : str
        The name of the structure.
        This is used only for display purposes.
    structure : str
        The type of structure that this is an instance of.
        Should be a string that appears in `core.ORDER`
    parameters : list[Parameter]
        The model parameters for this structure.
    n_rbins : int, default: 0
        Number of radial bins, only for non-parametric structures.
    maps : tuple[str, ...] | None, default: None
        Only for `offset` structures: `fnmatch` patterns of the names of the data
        (e.g. maps) the offset is added to. None adds it to all data of the datasets
        the model is mapped to.

    Raises
    ------
    ValueError
        If `structure` is not a valid structure.
        If we have the wrong number of parameters.
        If `maps` is set for a structure that is not an `offset`.
    """

    name: str
    structure: str
    parameters: list[Parameter]
    n_rbins: int = 0
    maps: tuple[str, ...] | None = None

    def __post_init__(self):
        self.structure = self.structure.lower()
        if self.maps is not None:
            if self.structure != "offset":
                raise ValueError(f"{self.name}: only offset structures take maps")
            self.maps = (self.maps,) if isinstance(self.maps, str) else tuple(self.maps)
        # Check that this is a valid structure
        if self.structure not in STRUCT_N_PAR.keys():
            raise ValueError(f"{self.name} has invalid structure: {self.structure}")
        # Check that we have the correct number of params
        if len(self.parameters) != STRUCT_N_PAR[self.structure]:
            raise ValueError(
                f"{self.name} has incorrect number of parameters, expected {STRUCT_N_PAR[self.structure]} for {self.structure} but was given {len(self.parameters)}"
            )

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, tuple]:
        children = tuple(self.parameters)
        aux_data = (self.name, self.structure, self.n_rbins, self.maps)

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        name, structure, n_rbins, maps = aux_data
        parameters = children

        return cls(name, structure, list(parameters), n_rbins, maps)
