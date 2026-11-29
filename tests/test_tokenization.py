import re
import unittest

from tokenization import TokenVault


class TokenVaultTests(unittest.TestCase):
    def test_tokens_are_stable_within_a_vault_and_random_between_vaults(self):
        first_vault = TokenVault()
        second_vault = TokenVault()

        token = first_vault.tokenize("John Smith", "person")

        self.assertRegex(token, r"^\[PERSON_[A-Za-z0-9_-]{22}\]$")
        self.assertEqual(first_vault.tokenize("John Smith", "full_name"), token)
        self.assertNotEqual(second_vault.tokenize("John Smith", "person"), token)

    def test_restore_replaces_only_issued_tokens(self):
        vault = TokenVault()
        token = vault.tokenize("alice@example.com", "email")

        restored, counts = vault.restore_text(f"Contact {token}; keep [EMAIL_unknown].")

        self.assertEqual(
            restored, "Contact alice@example.com; keep [EMAIL_unknown]."
        )
        self.assertEqual(counts, {"email": 1})


if __name__ == "__main__":
    unittest.main()
