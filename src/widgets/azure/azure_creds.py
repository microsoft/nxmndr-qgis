# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os


def get_azure_api_key():
    """Read the Azure API key from a .creds file in the user's home directory."""
    creds_path = os.path.expanduser("~/.creds")
    if not os.path.exists(creds_path):
        return None
    with open(creds_path, "r") as f:
        for line in f:
            if line.strip().startswith("AZURE_API_KEY="):
                return line.strip().split("=", 1)[1]
    return None
