"""Erreurs métier de l'API, converties en réponses JSON par main.py."""


class InsuraFraudError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidFileError(InsuraFraudError):
    status_code, code = 400, "invalid_file"


class FileTooLargeError(InsuraFraudError):
    status_code, code = 413, "file_too_large"


class InvalidReportError(InsuraFraudError):
    """Le document n'est pas un rapport d'expertise valide."""
    status_code, code = 422, "invalid_report"


class ExtractionError(InsuraFraudError):
    status_code, code = 502, "extraction_failed"


class ModelNotReadyError(InsuraFraudError):
    status_code, code = 503, "model_not_ready"


class ExplainabilityError(InsuraFraudError):
    status_code, code = 500, "explainability_failed"
