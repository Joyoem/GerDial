# Restore the GitHub snapshot

Run the following commands from this snapshot directory:

    sha256sum -c PART_SHA256SUMS

    for d in volumes/*/; do
        name="$(basename "$d")"
        cat "$d"/part-* > "$name"
    done

    sha256sum -c SHA256SUMS

Extract reconstructed archives into a new empty directory.

Do not overwrite an active research project.

FILE_INDEX.csv contains original file paths and checksums.
