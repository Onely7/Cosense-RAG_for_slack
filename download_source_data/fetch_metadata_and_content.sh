#!/bin/bash
# This script fetches source metadata and content from Scrapbox.

# Check and change shell settings
set -eux

source ./.env

uv run python fetch_metadata.py \
    --base-url "https://scrapbox.io" \
    --project $COSENSE_PROJECT_NAME \
    --sid $COSENSE_SID \
    --output $METADATA_FILE_PATH \
    --max-doc-num 30000

echo "Metadata fetching completed."

uv run python fetch_content.py \
    --base-url "https://scrapbox.io" \
    --project $COSENSE_PROJECT_NAME \
    --sid $COSENSE_SID \
    --metadata $METADATA_FILE_PATH \
    --output $SOURCE_JSONL_PATH \
    --max-doc-num 30000

echo "Content fetching completed."
echo "All operations completed successfully!!"
