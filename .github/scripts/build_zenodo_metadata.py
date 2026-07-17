#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pyyaml",
# ]
# ///

# SPDX-FileCopyrightText: 2026 Hendrik Kleikamp, Petar Mlinarić, Stephan Rave, Felix Schindler
# SPDX-License-Identifier: BSD-2-Clause

import json
import sys

import yaml

version, sha = sys.argv[1], sys.argv[2]

with open("CITATION.cff", encoding="utf-8") as fh:
    cff = yaml.safe_load(fh)

creators = []
for a in cff.get("authors", []):
    entry = {"name": f"{a['family-names']}, {a['given-names']}"}
    orcid = a.get("orcid")
    if orcid:
        # Zenodo wants the bare 0000-0000-0000-0000 identifier.
        entry["orcid"] = orcid.rsplit("/", 1)[-1]
    creators.append(entry)

repo = cff["repository-code"].rstrip("/")
metadata = {
    "metadata": {
        "upload_type": "software",
        "title": cff["title"],
        "description": cff.get("abstract", cff["title"]).strip(),
        "creators": creators,
        "access_right": "open",
        "license": cff["license"],
        "version": version,
        "keywords": cff.get("keywords", []),
        "related_identifiers": [
            {
                "relation": "isSupplementTo",
                "identifier": repo,
                "resource_type": "software",
            },
            {
                "relation": "isDerivedFrom",
                "identifier": f"{repo}/tree/{sha}",
                "resource_type": "software",
            },
        ],
    }
}

with open("zenodo-metadata.json", "w", encoding="utf-8") as fh:
    json.dump(metadata, fh, indent=2, ensure_ascii=False)

print(":: Zenodo metadata:")
print(json.dumps(metadata, indent=2, ensure_ascii=False))
