"""Small CLI wrapper to call notebook_runner.main()
This file exists so PyInstaller can pick up a small entrypoint to build an exe.
"""
import sys
from notebook_runner import main

if __name__ == '__main__':
    main(sys.argv[1:])
