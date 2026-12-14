"""Domain exceptions for invalid business data."""


class DomainError(Exception):
    """Base class for errors that come from business rules."""


class InvalidProductIdError(DomainError):
    def __init__(self, product_id: str) -> None:
        self.product_id = product_id
        super().__init__(
            "Product id must be a numeric Wildberries identifier (1-20 digits). "
            f"Received: {product_id!r}"
        )


class InvalidDateRangeError(DomainError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
