from __future__ import annotations

from collections.abc import Mapping

from project_ai.encoding.errors import RegistryError
from project_ai.encoding.symbolic import SymbolicVariable, VariableKey, VariableRole


def _check_name(name: object, label: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise RegistryError(f"{label} must be a non-empty string")
    return name


def _check_positive_size(size: object, label: str) -> int:
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise RegistryError(f"{label} must be a positive integer")
    return size


class VariableRegistry:
    def __init__(self) -> None:
        self._variables: dict[VariableKey, SymbolicVariable] = {}
        self._names: dict[str, VariableKey] = {}

    def input_vector(self, name: str, size: int) -> tuple[SymbolicVariable, ...]:
        vector_name = _check_name(name, "input variable name")
        vector_size = _check_positive_size(size, "input variable size")
        return tuple(
            self._allocate(
                VariableKey(
                    invocation=vector_name,
                    role=VariableRole.INPUT,
                    layer=-1,
                    index=index,
                ),
                f"input:{vector_name}[{index}]",
            )
            for index in range(vector_size)
        )

    def allocate(
        self,
        invocation: str,
        role: VariableRole,
        layer: int,
        index: int,
    ) -> SymbolicVariable:
        invocation_name = _check_name(invocation, "invocation id")
        if not isinstance(role, VariableRole):
            raise RegistryError("variable role must be a VariableRole")
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise RegistryError("variable layer must be a non-negative integer")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise RegistryError("variable index must be a non-negative integer")
        return self._allocate(
            VariableKey(
                invocation=invocation_name, role=role, layer=layer, index=index
            ),
            f"{invocation_name}.{role.value}.L{layer}[{index}]",
        )

    def require_input_vector(self, variables: tuple[SymbolicVariable, ...]) -> None:
        input_keys = {key for key in self._variables if key.role is VariableRole.INPUT}
        registered_inputs = {self._variables[key] for key in input_keys}
        for variable in variables:
            if variable not in registered_inputs:
                raise RegistryError(f"unregistered input variable: {variable.name!r}")

    def variables(self) -> Mapping[VariableKey, SymbolicVariable]:
        return dict(self._variables)

    def _allocate(self, key: VariableKey, name: str) -> SymbolicVariable:
        existing = self._variables.get(key)
        if existing is not None:
            return existing
        owner = self._names.get(name)
        if owner is not None and owner != key:
            raise RegistryError(f"symbolic variable name already used: {name!r}")
        variable = SymbolicVariable(name)
        self._variables[key] = variable
        self._names[name] = key
        return variable
