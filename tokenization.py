import re
import secrets
from collections import Counter


class TokenVault:
    """Reversible PII token map scoped to one chat-completion request."""

    def __init__(self) -> None:
        self._original_to_token: dict[str, str] = {}
        self._token_to_original: dict[str, str] = {}
        self._token_labels: dict[str, str] = {}
        self._restore_pattern: re.Pattern[str] | None = None

    def tokenize(
        self, original: str, label: str, reason: str | None = None
    ) -> str:
        existing = self._original_to_token.get(original)
        if existing is not None:
            return existing

        safe_label = (
            re.sub(r"[^A-Z0-9_]+", "_", label.upper()).strip("_")[:32] or "PII"
        )
        token = f"[{safe_label}_{secrets.token_urlsafe(16)}]"
        while token in self._token_to_original:
            token = f"[{safe_label}_{secrets.token_urlsafe(16)}]"

        self._original_to_token[original] = token
        self._token_to_original[token] = original
        self._token_labels[token] = reason or safe_label.lower()
        self._restore_pattern = None
        return token

    def restore_text(self, value: str) -> tuple[str, Counter]:
        if not self._token_to_original:
            return value, Counter()

        if self._restore_pattern is None:
            alternatives = "|".join(
                re.escape(token)
                for token in sorted(self._token_to_original, key=len, reverse=True)
            )
            self._restore_pattern = re.compile(alternatives)

        counts = Counter()

        def restore(match: re.Match[str]) -> str:
            token = match.group(0)
            counts[self._token_labels[token]] += 1
            return self._token_to_original[token]

        return self._restore_pattern.sub(restore, value), counts
