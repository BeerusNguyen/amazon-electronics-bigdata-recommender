"""Dataproc Serverless entry point that runs any project module, like ``python -m <module>``.

Usage (as the batch main file): entry_module.py <module> [module arguments...]
``src`` comes from the ``--py-files`` zip. Used for the T33 builder and validator.
"""
import runpy
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: entry_module.py <module> [args...]")
    module = sys.argv[1]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
