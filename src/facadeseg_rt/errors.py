"""Expected failures. The command line prints the message and exits with the matching code."""


class FacadeSegError(Exception):
    exit_code = 1


class InputError(FacadeSegError):
    """A file is missing, damaged or of an unsupported type."""

    exit_code = 3


class WeightsError(FacadeSegError):
    """Model weights are missing, damaged or could not be downloaded."""

    exit_code = 4


class DataError(FacadeSegError):
    """A dataset does not match what its adapter expects, or a split leaks."""

    exit_code = 5


class LicenceError(FacadeSegError):
    """A dataset is not allowed on the requested track."""

    exit_code = 6


class ResourceError(FacadeSegError):
    """The machine ran out of memory for the requested size."""

    exit_code = 7


class MissingExtraError(FacadeSegError):
    """The command needs an optional dependency group."""

    exit_code = 8
