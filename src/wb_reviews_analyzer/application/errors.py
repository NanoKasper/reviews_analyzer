"""Failures while talking to Wildberries or a language model."""


class ApplicationError(Exception):
    """Base class for use-case failures caused by external systems."""


class ProductNotFoundError(ApplicationError):
    def __init__(self, product_id: str) -> None:
        self.product_id = product_id
        super().__init__(f"Wildberries has no feedback card for product {product_id}")


class SourceUnavailableError(ApplicationError):
    def __init__(self, product_id: str, detail: str) -> None:
        self.product_id = product_id
        super().__init__(f"Wildberries is unavailable for product {product_id}: {detail}")


class InvalidSourcePayloadError(ApplicationError):
    def __init__(self, product_id: str, detail: str) -> None:
        self.product_id = product_id
        super().__init__(
            f"Wildberries returned an unexpected payload for product {product_id}: {detail}"
        )


class RateLimitError(ApplicationError):
    def __init__(self, product_id: str) -> None:
        self.product_id = product_id
        super().__init__(f"Wildberries rate limit reached for product {product_id}")


class LlmNotConfiguredError(ApplicationError):
    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(
            f"Language model provider '{provider}' is not configured. "
            "Set LLM_API_KEY for OpenRouter, or LLM_PROVIDER=ollama for a local model."
        )


class LlmError(ApplicationError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"Language model request failed: {detail}")
