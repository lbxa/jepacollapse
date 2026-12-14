# Neural network diagram atlas

A reusable TikZ collection based on the supplied LeCun and Canziani lecture slides. It contains 35 redraws and 64 source figure extracts. The variational autoencoder carries forward the earlier lecture-photo redraw and its color-coded KL equation.

## Use a diagram

Keep the package and figures directory next to your LaTeX document. Load the package in your preamble and insert the figure you want.

    \usepackage{amsmath}
    \usepackage{nn-diagrams}

    \input{figures/24-transformer-encoder.tex}

Run the following from this directory to compile the atlas or export one tightly cropped figure.

    pdflatex catalog.tex
    pdflatex -jobname=attention '\def\NNFigure{22-attention-circuit}\input{standalone.tex}'
    pdftoppm -r 450 -jpeg -jpegopt quality=98 -singlefile attention.pdf attention

Without a figure override, the standalone file builds the classifier. Use the filename stem from the chosen file in the figures directory. To adapt a figure, edit its nodes, edges, or labels. Everything uses ordinary TikZ coordinates, relative positioning, and loops.

## Shared visual grammar

| Role | TikZ style | Default color |
| --- | --- | --- |
| Input or observed target | nn input | Blue |
| Hidden state or learned latent | nn latent | Green |
| Prediction or reconstruction | nn output | Purple |
| Prior noise, control, or gate parameter | nn variable=nnPrior | Rust |
| Cost or regularizer | nn term | Rose |
| Encoder or predictor | nn encoder | Violet |
| Decoder | nn decoder | Teal |
| Generic layer | nn layer | Ink |
| Sum, product, or other primitive | nn operator | Slate |
| Forward path | nn arrow | Slate |
| Gradient path | nn backward | Dashed rose |

Use nn small for compact symbols and nn compact for compact blocks. Add a fitted nn group node with nnbracket for parenthetical branches. Override a palette entry with a color alias such as \colorlet{nnLatent}{teal}. Use native TikZ options for individual fills, arrow paths, distances, and node sizes.

Recurring layouts include a target wired directly into its cost, recurrent transitions unfolded into repeated columns, and a residual path routed around a transform. The attention diagrams keep queries separate from source keys and values. The target-propagation and denoising examples mark initialization or training-only paths.

## Layout checks

See [STYLE-GUIDE.md](STYLE-GUIDE.md) for spacing, routing, and clearance rules.
Run python tools/check_layout.py to audit all 35 figures before exporting.

## Trace a redraw to the slides

- figures.tsv lists each redraw, its family, and the pattern it illustrates.
- source-extracts/decks.tsv lists all 18 reviewed PDFs. Page numbers refer to their positions in the PDF, starting at 1.
- source-extracts/manifest.tsv maps each crop to a redraw number and records the crop rectangle in thousandths of that slide's width and height. An optional mask covers adjacent slide content that would otherwise intrude into a rectangular crop. The filenames begin with the deck ID and PDF page number.
- The source PDFs preserve the original artwork inside the crop, including any existing raster content. The TikZ redraws standardize spacing and color and sometimes simplify repeated units or reorganize the slide layout.
- The inventory omits plot-only, text-only, and code-only material. When several slide builds repeat the same architecture, the crops favor the version that shows the structure most clearly. Selected variations include a crop of each useful view.
- To regenerate the crops, install PyMuPDF and run python tools/extract_sources.py path/to/slide-pdfs from this directory. The original deck filenames must match the deck index.
