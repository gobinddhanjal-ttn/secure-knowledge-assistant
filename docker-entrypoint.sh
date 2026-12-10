#!/bin/sh
set -e
if [ ! -f "$CHROMA_DIR/chroma.sqlite3" ]; then
    echo "No index found in $CHROMA_DIR: ingesting sample_docs"
    python -m app.ingest
fi
exec "$@"