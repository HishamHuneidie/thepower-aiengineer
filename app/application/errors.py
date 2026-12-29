"""
Application errors: what can go wrong, in words the API can show to the user
"""


class ServiceUnavailableError(Exception):
    """An external service the assistant needs (LLM, database) is down or too slow"""

    def __init__(self, service: str, message: str):
        super().__init__(message)
        self.service = service  # 'llm' | 'database'
        self.message = message
