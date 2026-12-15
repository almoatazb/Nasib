# Corpus

Put your texts here as UTF-8 `.txt` files before running Nasib (this is the default `--corpus Corpus`):

- `KnownAuthors/`  texts of the candidate authors. The author is read from the header line `المؤلف: <name>` followed by a `-----` line.
- `UnknownTexts/`  the texts to attribute.

The texts used in the paper are not distributed with this package. Git ignores everything in this folder except this note and the two
placeholder files, so your own texts are never committed by accident. See the main README (“Corpus layout”).
