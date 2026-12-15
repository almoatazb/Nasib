# Release checklist (GitHub and Zenodo)

1. Create the repository `Nasib` under your GitHub account and push the contents of this folder.
2. In Zenodo, enable the GitHub integration for the repository (Account → GitHub).
3. On GitHub, create a release tagged `v1.0.0`. Zenodo archives it, reads `.zenodo.json`, and issues a DOI.
4. Add the DOI to `CITATION.cff`, `README.md` and the paper (Data and Code Availability section).
5. Texts are not included; the README states this under *Data availability*.

Checksums of all files are in `SHA256SUMS.txt`.
