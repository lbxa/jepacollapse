# Neural network diagram style guide

Use the role colors in the README consistently. Keep one dominant flow direction and reserve separate lanes for skips, gradients, and auxiliary inputs.

## Space by the edges of the nodes

- Start with the nn spacing style. It sets an 8 mm gap when using TikZ positioning such as right=of or above=of. Use an edge-to-edge gap of at least 6 mm for a short arrow with the default 2.8 mm tip. Add space when a junction or label shares that gap.
- Use on grid or absolute center coordinates for repeated columns and regular meshes. Measure clearance from the rendered outlines because long labels and mathematical notation can make a node wider.
- Keep labels at least 2 mm clear of unrelated ink. For an edge label, use a separate anchor or add an explicit offset. Move a label beside the route before shrinking the font. Leave an extra row for equations and legends.
- Give annotations and grouping outlines their own space. Leave an opening where a flow arrow enters an open bracket. Keep fitted panels at least 3 mm outside the enclosed shapes and taps.

## Route from visible ports

- Use the appropriate named anchors for turns and branches. A right-angle path should enter a top, bottom, or side port squarely. Put bends between nodes and keep arrowheads clear of other outlines.
- Draw a shared trunk once. Use a junction dot where a signal splits or merges, then draw each branch from the dot.
- Place residual and gradient paths in a separate lane. Use the second lane for a backward pass when overlaying it would cross several forward paths.
- Lay out recurrent states above and below the local input and readout when both directions need to cross the same time step. Keep the opposing time arrows in separate rows.
- Dense connectivity can require crossings. The dense-layer, receptive-field, and shared-tap diagrams use thin wires without dots at crossings. Their node outlines and labels still need clearance.
- For a tensor stack, draw the front face and the exposed edges of the rear planes.

## Check before export

Run the checker from the package directory. It needs pdfLaTeX, PyMuPDF, and Pillow.

    python -m pip install pymupdf pillow
    python tools/check_layout.py

The checker builds one tightly cropped page per TikZ diagram. It reports a figure name, object types, and approximate point coordinates for overlapping shapes, labels, connectors, and wires. Only the three known connectivity meshes allow wire crossings. A nonzero exit means the report needs review.

Check an individual standalone export with the same tool.

    python tools/check_layout.py attention.pdf

Open the result at its intended display size. Inspect arrowheads, junctions, small math labels, and the space between neighboring blocks. The checker flags geometric overlaps within its sampling tolerance. Visual review is still needed for tight gaps, legibility, and whether an edge reaches the intended port.
