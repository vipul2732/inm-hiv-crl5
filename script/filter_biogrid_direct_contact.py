#!/usr/bin/env python3
"""
Filter BioGRID PSI-MITAB to direct physical contact interactions only.

Keeps rows whose Interaction Types field is PSI-MI direct interaction (MI:0407).
Optionally restricts to human-human pairs (taxid:9606), matching other project loaders.
HIV-1 Vif (UniProt P69723, taxid 11676) is kept as well, so virus-human
direct pairs are not dropped by the human-human filter.

Example:
  python script/filter_biogrid_direct_contact.py \\
    --input database/BIOGRID-ALL-5.0.253.mitab.txt \\
    --output database/BIOGRID-ALL-5.0.253.direct_contact.mitab.txt
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DIRECT_INTERACTION_MARKERS = (
    'psi-mi:"MI:0407"(direct interaction)',
    "MI:0407",
    "(direct interaction)",
)
UNIPROT_PATTERN = re.compile(r"uniprot/(?:swiss-prot|trEMBL):([A-Z0-9-]+)")
# HIV-1 Vif is not taxid 9606. Keep its direct pairs when the human-only filter is on.
DEFAULT_INCLUDE_UNIPROTS = frozenset({"P69723"})


def is_direct_interaction(interaction_types: str) -> bool:
    text = interaction_types.strip().lower()
    return any(marker.lower() in text for marker in DIRECT_INTERACTION_MARKERS)


def is_human_pair(taxid_a: str, taxid_b: str) -> bool:
    return taxid_a.strip() == "taxid:9606" and taxid_b.strip() == "taxid:9606"


def extract_uniprot_pairs(alt_a: str, alt_b: str) -> set[tuple[str, str]]:
    ids_a = set(UNIPROT_PATTERN.findall(alt_a))
    ids_b = set(UNIPROT_PATTERN.findall(alt_b))
    pairs: set[tuple[str, str]] = set()
    for up_a in ids_a:
        for up_b in ids_b:
            if up_a and up_b and up_a != up_b:
                pairs.add(tuple(sorted((up_a, up_b))))
    return pairs


def _row_uniprots(alt_a: str, alt_b: str) -> set[str]:
    return set(UNIPROT_PATTERN.findall(alt_a)) | set(UNIPROT_PATTERN.findall(alt_b))


def filter_biogrid_mitab(
    input_file: Path,
    output_file: Path,
    human_only: bool = True,
    include_uniprots: frozenset[str] | set[str] | None = None,
) -> dict:
    input_file = input_file.resolve()
    output_file = output_file.resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    keep_accessions = {u.strip().upper() for u in (include_uniprots or set()) if u and str(u).strip()}
    total_rows = 0
    kept_rows = 0
    included_extra_rows = 0
    unique_pairs: set[tuple[str, str]] = set()

    with open(input_file, "r", encoding="utf-8", errors="ignore") as fin, open(
        output_file, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if line.startswith("#"):
                fout.write(line)
                continue

            fields = line.rstrip("\n").split("\t")
            if len(fields) < 12:
                continue

            total_rows += 1
            if not is_direct_interaction(fields[11]):
                continue
            human_pair = is_human_pair(fields[9], fields[10])
            extra_hit = bool(keep_accessions) and bool(
                _row_uniprots(fields[2], fields[3]) & keep_accessions
            )
            if human_only and not human_pair and not extra_hit:
                continue
            if human_only and not human_pair and extra_hit:
                included_extra_rows += 1

            fout.write(line)
            kept_rows += 1
            unique_pairs.update(extract_uniprot_pairs(fields[2], fields[3]))

            if kept_rows % 50000 == 0:
                logger.info("  kept %d rows so far...", kept_rows)

    stats = {
        "input_file": str(input_file),
        "output_file": str(output_file),
        "human_only": human_only,
        "include_uniprots": sorted(keep_accessions),
        "interaction_type": "direct interaction (PSI-MI:MI:0407)",
        "total_data_rows_read": total_rows,
        "rows_kept": kept_rows,
        "nonhuman_rows_kept_for_include_uniprot": included_extra_rows,
        "unique_uniprot_pairs": len(unique_pairs),
    }
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Filter BioGRID MITAB to direct interaction (MI:0407) rows."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("database/BIOGRID-ALL-5.0.253.mitab.txt"),
        help="Input BioGRID MITAB file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("database/BIOGRID-ALL-5.0.253.direct_contact.mitab.txt"),
        help="Output filtered MITAB file",
    )
    parser.add_argument(
        "--all-species",
        action="store_true",
        help="Keep all species (default: human-human only, taxid:9606)",
    )
    parser.add_argument(
        "--include-uniprot",
        action="append",
        default=None,
        help=(
            "Also keep direct pairs that include this UniProt accession "
            "(default: P69723, HIV-1 Vif). Repeat for more than one."
        ),
    )
    args = parser.parse_args()
    include_uniprots = (
        set(args.include_uniprot)
        if args.include_uniprot is not None
        else set(DEFAULT_INCLUDE_UNIPROTS)
    )

    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")

    logger.info("Filtering %s", args.input)
    stats = filter_biogrid_mitab(
        args.input,
        args.output,
        human_only=not args.all_species,
        include_uniprots=include_uniprots,
    )

    logger.info("Done.")
    logger.info("  Rows read: %d", stats["total_data_rows_read"])
    logger.info("  Rows kept: %d", stats["rows_kept"])
    logger.info("  Unique UniProt pairs: %d", stats["unique_uniprot_pairs"])
    logger.info(
        "  Non-human rows kept for included accessions: %d",
        stats["nonhuman_rows_kept_for_include_uniprot"],
    )
    logger.info("  Wrote: %s", stats["output_file"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
