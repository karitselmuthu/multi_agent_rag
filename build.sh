#!/bin/sh
# Build the Lambda package without Docker: app code + Linux x86_64 wheels (Python 3.12) into build/.
set -e
rm -rf build && mkdir build
cp app/*.py build/
uv pip install --quiet --target build --python-platform x86_64-manylinux2014 --python-version 3.12 -r app/requirements.txt
du -sh build
