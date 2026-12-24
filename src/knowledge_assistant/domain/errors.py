class EvidenceVerificationError(ValueError):
    """Evidence or generated claims could not be verified against the selected scope."""


class ModelSelectionError(EvidenceVerificationError):
    """The model selected a reference absent from the current evidence table."""


class ModelFormatError(EvidenceVerificationError):
    """A completed response did not match the answer schema."""


class ModelCompletionError(EvidenceVerificationError):
    """An incomplete or refused response must not be retried as a selection error."""
