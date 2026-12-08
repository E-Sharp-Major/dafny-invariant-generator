class DafnyInvariantError(Exception):
    """Base class for all errors raised deliberately by this application"""


class ConfigError(DafnyInvariantError):
    """Invalid or contradictory configuration (e.g. the output path equals the input path)"""


class DafnySyntaxError(ConfigError):
    """The input program does not parse or type-check, so no invariant can help"""

    def __init__(self, errors) -> None:
        self.errors = tuple(errors)
        super().__init__("the program does not parse or type-check:\n\n" + "\n\n".join(self.errors))


class InfrastructureError(DafnyInvariantError):
    """An external component (LM Studio, Dafny, filesystem) is unusable"""


class LLMUnavailableError(InfrastructureError):
    """The LLM server cannot be reached or returned an unusable response"""


class ModelNotFoundError(InfrastructureError):
    """The requested model id is not known to the LLM server"""


class DafnyNotFoundError(InfrastructureError):
    """The Dafny executable could not be found or started"""