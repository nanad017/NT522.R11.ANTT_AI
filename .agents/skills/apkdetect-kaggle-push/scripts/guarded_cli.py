"""Kaggle CLI entry point with the shared kernel push guard."""
import os
import sys

from kaggle.cli import api, main

from push_guard import guard_cli

sys.argv[0] = "kaggle"
guard_cli(api, os.environ.get("KAGGLE_PUSH_EXPECTED_ACCOUNT"))
main()
