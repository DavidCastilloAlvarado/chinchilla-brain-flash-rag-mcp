# Documents

Put the markdown, text, and PDF files that you want to index here, or point
`directories` in `config.json` at any other folders. Subfolders are included
recursively.

To include images (JPEG, PNG, WebP, GIF, BMP, or TIFF), set
`"index_images": true` in `config.json` and use an embedding endpoint that
accepts image embeddings. Images are reduced and re-encoded as JPEG before
embedding; the source files are not modified.
