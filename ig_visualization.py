"""RDKit atom-level integrated-gradient visualization utilities."""

import re
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

try:
    from matplotlib import colormaps
except ImportError:  # matplotlib < 3.5
    import matplotlib.cm as cm
    colormaps = None

ATOM_TOKEN_RE = re.compile(
    r"^(?:\[[^\[\]]+\]|Br?|Cl?|Si|Se|As|se|as|B|C|N|O|P|S|F|I|b|c|n|o|p|s|\*)$"
)


def pollutant_tokens_and_smiles(src_tokens):
    """Split tokenized reaction source at the first dot delimiter."""
    try:
        dot_idx = list(src_tokens).index(".")
    except ValueError as exc:
        raise ValueError("Source SMILES must contain '.' between pollutant and oxidant") from exc
    tokens = list(src_tokens[:dot_idx])
    if not tokens:
        raise ValueError("No pollutant tokens occur before the first '.' delimiter")
    return tokens, "".join(tokens), dot_idx


def atom_level_ig(src_tokens, token_ig):
    pollutant_tokens, pollutant_smiles, dot_idx = pollutant_tokens_and_smiles(src_tokens)
    token_ig = np.asarray(token_ig, dtype=float).reshape(-1)
    if len(token_ig) != len(src_tokens):
        raise ValueError(
            "Token IG length ({}) does not match source token length ({})".format(
                len(token_ig), len(src_tokens)
            )
        )
    mol = Chem.MolFromSmiles(pollutant_smiles)
    if mol is None:
        raise ValueError("RDKit cannot parse pollutant SMILES: {}".format(pollutant_smiles))
    atom_positions = [i for i, token in enumerate(pollutant_tokens) if ATOM_TOKEN_RE.fullmatch(token)]
    if len(atom_positions) != mol.GetNumAtoms():
        raise ValueError(
            "SMILES atom-token alignment failed: {} atom tokens but RDKit parsed {} atoms. "
            "Pollutant SMILES: {}".format(len(atom_positions), mol.GetNumAtoms(), pollutant_smiles)
        )
    values = token_ig[atom_positions]
    return pollutant_smiles, mol, values, atom_positions


def draw_atom_ig(smiles, atom_ig, output_path, global_scale=None,
                 canvas_size=(1100, 760), font_size=42, note_font_scale=0.65):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit cannot parse SMILES: {}".format(smiles))
    atom_ig = np.asarray(atom_ig, dtype=float).reshape(-1)
    if atom_ig.size != mol.GetNumAtoms():
        raise ValueError("Atom IG length does not match RDKit atom count")
    if not np.isfinite(atom_ig).all():
        raise ValueError("Atom IG contains NaN or infinite values")

    scale = float(global_scale) if global_scale is not None else float(np.max(np.abs(atom_ig)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    clipped = np.clip(atom_ig / scale, -1.0, 1.0)
    cmap = colormaps["coolwarm"] if colormaps is not None else cm.get_cmap("coolwarm")

    atom_colors = {}
    atom_radii = {}
    for idx, value in enumerate(clipped):
        atom_colors[idx] = tuple(float(x) for x in cmap((value + 1.0) / 2.0)[:3])
        atom_radii[idx] = 0.28 + 0.16 * abs(float(value))
        mol.GetAtomWithIdx(idx).SetProp("atomNote", "{:+.3f}".format(atom_ig[idx]))

    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(int(canvas_size[0]), int(canvas_size[1]))
    options = drawer.drawOptions()
    options.fixedFontSize = int(font_size)
    options.annotationFontScale = float(note_font_scale)
    options.fillHighlights = True
    options.continuousHighlight = False
    drawer.DrawMolecule(
        mol,
        legend="",
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightBonds=[],
        highlightAtomColors=atom_colors,
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()

    svg = drawer.GetDrawingText()
    neg_rgb = cmap(0.0)
    mid_rgb = cmap(0.5)
    pos_rgb = cmap(1.0)
    neg_hex = "#{:02x}{:02x}{:02x}".format(*[int(255 * x) for x in neg_rgb[:3]])
    mid_hex = "#{:02x}{:02x}{:02x}".format(*[int(255 * x) for x in mid_rgb[:3]])
    pos_hex = "#{:02x}{:02x}{:02x}".format(*[int(255 * x) for x in pos_rgb[:3]])
    legend_y = int(canvas_size[1]) - 22
    legend = (
        '<g transform="translate(35,{})">'.format(legend_y)
        + '<text x="0" y="0" font-size="18" fill="#222">Atom IG</text>'
        + '<rect x="105" y="-17" width="28" height="16" fill="{}"/>'.format(neg_hex)
        + '<text x="140" y="0" font-size="16" fill="#222">Negative</text>'
        + '<rect x="245" y="-17" width="28" height="16" fill="{}"/>'.format(mid_hex)
        + '<text x="280" y="0" font-size="16" fill="#222">Zero</text>'
        + '<rect x="345" y="-17" width="28" height="16" fill="{}"/>'.format(pos_hex)
        + '<text x="380" y="0" font-size="16" fill="#222">Positive</text>'
        + '</g>'
    )
    svg = svg.replace("</svg>", legend + "</svg>")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")
    return output_path
