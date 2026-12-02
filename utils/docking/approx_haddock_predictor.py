import math
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clean_seq(seq: str) -> str:
    if not seq:
        return ""
    s = str(seq).upper().replace("T", "U")
    return "".join(ch for ch in s if ch in {"A", "C", "G", "U"})


def _kmer_set(seq: str, k: int = 3) -> Set[str]:
    if len(seq) < k:
        return {seq} if seq else set()
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def _ordered_unique(items: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


@dataclass
class _Mol:
    coords: np.ndarray
    radii: np.ndarray
    charges: np.ndarray
    hydrophobic: np.ndarray
    center: np.ndarray
    atom_count: int


class ApproxHADDOCKScorePredictor:
    """
    Approximate HADDOCK-style rescoring for Boltz-predicted complexes.

    This class now focuses on reading an already predicted protein-RNA complex
    structure (PDB by default, MMCIF when `gemmi` is available) and rescoring
    the realized interface with HADDOCK-inspired energy terms.
    """

    REFERENCE_TARGET_ENV = "APPROX_HADDOCK_REFERENCE_TARGET"
    DEFAULT_REFERENCE_TARGET = "cd3"
    APTAMER_5P_FLANK = "ACUUGGCCA"
    APTAMER_3P_FLANK = "CUGCAGGGCCAAGUG"

    _REFERENCE_TARGET_ALIASES = {
        "": "cd3",
        "default": "cd3",
        "cd3": "cd3",
        "cd3e": "cd3",
        "cd3epsilon": "cd3",
        "cde3": "cd3",
        "rbd": "rbd",
        "sars_cov_2_rbd": "rbd",
        "sarscov2_rbd": "rbd",
        "myc": "myc",
        "cmyc": "myc",
        "c_myc": "myc",
        "mycmax": "myc_max",
        "myc_max": "myc_max",
        "myc-max": "myc_max",
        "cmycmax": "myc_max",
        "c_myc_max": "myc_max",
        "c-myc-max": "myc_max",
    }

    TARGET_VALIDATED_APTAMERS: Dict[str, Dict[str, str]] = {
        "cd3": {
            # Legacy built-ins kept for backward compatibility.
            "Post-AI-15": "GGGUGGGGGGCCAUUCUUCUUG",
            "Post-AI-17": "AUGUCGAUCGACUGUCUUGU",
            "Post-AI-19": "UCGUUUCCCGUAUCGCAAAU",
            "Post-AI-48": "GGACCAACUUGAAAUACAACC",
            "ZUCH-1": (
                "AUCGUCUGCUCCGUCCAAUACCGCG"
                "GGGUGGGUCUAGUGUGGAUGUUUAGG"
                "GGGCGGUUUGGUGUGAGGUCGUGCG"
            ),
            "OSJ-T3": "GCCGCGGGGUGGGUCUAGUGUGGAUGUUUAGGGGGCGGC",
            # Target-specific curated set supplied for CD3epsilon.
            "CD3e Post-AI-19": "UCGUUUCCCGUAUCGCAAAU",
            "CD3e Post-AI-34": "AUAGUGUGUGUCGGGUUUAA",
            "CD3e Post-AI-38": "AUUGACCGUCGCGGGGUACA",
            "CD3e Pre-AI Lead1": "UGCGACUAGCUUCGCUAUGG",
            "CD3e Pre-AI Lead2": "AAGAACUCUGAAUCGGGGAA",
        },
        "rbd": {
            "RBD Post-AI-2": "CAUGAUGCUGUGGCCACGCA",
            "RBD Post-AI-4": "CAUGUCUAUAGCCAUGCUAC",
            "RBD Post-AI-12": "GGAUUGGGGCCCCCAAAGAU",
            "RBD Post-AI-14": "GCGUCCGUGUCAGGAAGCGG",
            "RBD Lead of 2nd round": "CGUCGACUGAAAUCCUCUUC",
            "RBD Lead of 5th round": "AUUACCGUAGUUUUUGUAGU",
            "RBD Pre-AI-10": "GUGAUAGGAACCGGCUGGAG",
            "RBD Pre-AI-37": "GAUCUGGGUUCCCCUUGAGC",
        },
        "myc": {
            "c-Myc Post-AI-34": "UGCCGGUUACGGUCGGUAUC",
            "c-Myc Post-AI-37": "ACGCGACGCAUCUGCUAUGA",
            "c-Myc Post-AI-38": "GAUGACGGCAGAUGCUUUAG",
            "c-Myc Post-AI-41": "AGCGUGUCCGUCGGUAGUCG",
            "c-Myc Post-AI-44": "AGAUGAUCGCCGUCGUCCGA",
            "c-Myc Post-AI-56": "AUCGAUCGAAUUCCAGCUGG",
            "c-Myc Post-AI-67": "GACUGUCUCUAGCUGCAUAG",
            "c-Myc Pre-AI Lead 1": "GCGAAAAUUACGCCGAUGGG",
            "c-Myc Pre-AI Lead 2": "UUAUAGCUCAGGCCACAAUG",
        },
        # MYC_MAX currently reuses the curated c-Myc aptamer panel until a
        # separate target-specific validated set is provided.
        "myc_max": {
            "c-Myc Post-AI-34": "UGCCGGUUACGGUCGGUAUC",
            "c-Myc Post-AI-37": "ACGCGACGCAUCUGCUAUGA",
            "c-Myc Post-AI-38": "GAUGACGGCAGAUGCUUUAG",
            "c-Myc Post-AI-41": "AGCGUGUCCGUCGGUAGUCG",
            "c-Myc Post-AI-44": "AGAUGAUCGCCGUCGUCCGA",
            "c-Myc Post-AI-56": "AUCGAUCGAAUUCCAGCUGG",
            "c-Myc Post-AI-67": "GACUGUCUCUAGCUGCAUAG",
            "c-Myc Pre-AI Lead 1": "GCGAAAAUUACGCCGAUGGG",
            "c-Myc Pre-AI Lead 2": "UUAUAGCUCAGGCCACAAUG",
        },
    }

    _VDW_RADII = {
        "C": 1.70,
        "N": 1.55,
        "O": 1.52,
        "P": 1.80,
        "S": 1.80,
    }

    _RNA_RESNAMES = {
        "A",
        "C",
        "G",
        "U",
        "RA",
        "RC",
        "RG",
        "RU",
        "ADE",
        "CYT",
        "GUA",
        "URA",
    }

    _STAGE_WEIGHTS = {
        "it0": {"evdw": 0.01, "eelec": 1.0, "edesol": 1.0, "eair": 0.01, "bsa": -0.01},
        "it1": {"evdw": 1.0, "eelec": 1.0, "edesol": 1.0, "eair": 0.1, "bsa": -0.01},
        "water": {"evdw": 1.0, "eelec": 0.2, "edesol": 1.0, "eair": 0.1, "bsa": 0.0},
    }

    _STAGE_BLEND = {"it0": 0.2, "it1": 0.3, "water": 0.5}

    def __init__(
        self,
        receptor_path: str = "",
        target_len: int = 120,
        crop_mode: str = "full",
        window_stride: int = 1,
        receptor_chains: str = "",
        converted_receptor_pdb: str = "",
        output_root: str = "./output/approx_haddock_runs",
        ligand_chain_id: str = "R",
        pose_count: int = 48,
        score_stage: str = "it1",
        electrostatic_scale: float = 0.05,
        contact_cutoff: float = 6.0,
        bsa_atom_area: float = 3.5,
        score_temperature: float = 100.0,
        reference_bonus_weight: float = 0.0,
        use_default_validated_aptamers: bool = False,
        reference_target: str = "",
        na_desolvation_zero: bool = True,
        use_reference_as_air: bool = False,
        eair_base_penalty: float = 50.0,
        lower_is_better: bool = False,
        verbose: bool = False,
        protein_chain_ids: str = "",
        rna_chain_ids: str = "",
    ):
        # Legacy compatibility args are still accepted, but rescoring now only
        # depends on the predicted complex structure plus chain assignments.
        protein_ids = protein_chain_ids or receptor_chains
        rna_ids = rna_chain_ids or ligand_chain_id
        self.protein_chain_ids = self._parse_chain_ids(protein_ids)
        self.rna_chain_ids = self._parse_chain_ids(rna_ids)

        self.score_stage = str(score_stage).lower().strip()
        if self.score_stage not in {"it0", "it1", "water", "all"}:
            raise ValueError("--approx_score_stage must be one of: it0, it1, water, all")

        self.electrostatic_scale = float(electrostatic_scale)
        self.contact_cutoff = float(contact_cutoff)
        self.bsa_atom_area = float(bsa_atom_area)
        self.score_temperature = max(1e-6, float(score_temperature))
        self.reference_bonus_weight = max(0.0, float(reference_bonus_weight))
        self.na_desolvation_zero = bool(na_desolvation_zero)
        self.use_reference_as_air = bool(use_reference_as_air)
        self.eair_base_penalty = max(0.0, float(eair_base_penalty))
        self.verbose = bool(verbose)
        self.reference_target = self._normalize_reference_target(reference_target)

        refs = []
        if use_default_validated_aptamers:
            refs.extend(self._default_reference_sequences_for_target(self.reference_target))
        self.reference_sequences = self._prepare_reference_sequences(refs)
        self.reference_kmers = [_kmer_set(s, 3) for s in self.reference_sequences]

        if self.verbose:
            print(
                f"[ApproxHADDOCK] stage={self.score_stage}, "
                f"protein_chains={sorted(self.protein_chain_ids) or 'auto'}, "
                f"rna_chains={sorted(self.rna_chain_ids) or 'auto'}, "
                f"reference_target={self.reference_target}, "
                f"use_reference_as_air={self.use_reference_as_air}, refs={len(self.reference_sequences)}"
            )

    @staticmethod
    def _resolve_path(path: Union[str, Path], base_dir: Path) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        return p

    @staticmethod
    def _parse_chain_ids(chain_ids: Union[str, Sequence[str], None]) -> Set[str]:
        if chain_ids is None:
            return set()
        if isinstance(chain_ids, str):
            items = [x.strip() for x in chain_ids.split(",")]
        else:
            items = [str(x).strip() for x in chain_ids]
        return {x for x in items if x}

    @classmethod
    def _normalize_reference_target(cls, target: str) -> str:
        raw = str(target or os.environ.get(cls.REFERENCE_TARGET_ENV, cls.DEFAULT_REFERENCE_TARGET)).strip().lower()
        raw = raw.replace(" ", "_").replace("-", "_")
        canonical = cls._REFERENCE_TARGET_ALIASES.get(raw, raw)
        if canonical not in cls.TARGET_VALIDATED_APTAMERS:
            available = ", ".join(sorted(cls.TARGET_VALIDATED_APTAMERS))
            raise ValueError(
                f"Unknown reference_target={target or raw!r}. "
                f"Available targets: {available}. "
                f"You can also set {cls.REFERENCE_TARGET_ENV}=cd3|rbd|myc|myc_max."
            )
        return canonical

    @classmethod
    def _expand_reference_variants(cls, seq: str) -> List[str]:
        clean = _clean_seq(seq)
        if not clean:
            return []
        variants = [clean]
        has_known_flanks = clean.startswith(cls.APTAMER_5P_FLANK) and clean.endswith(cls.APTAMER_3P_FLANK)
        if not has_known_flanks:
            flanked = f"{cls.APTAMER_5P_FLANK}{clean}{cls.APTAMER_3P_FLANK}"
            if len(flanked) == 44:
                variants.append(flanked)
        return _ordered_unique(variants)

    @classmethod
    def _default_reference_sequences_for_target(cls, target: str) -> List[str]:
        seqs = []
        for seq in cls.TARGET_VALIDATED_APTAMERS[target].values():
            seqs.extend(cls._expand_reference_variants(seq))
        return _ordered_unique(seqs)

    @classmethod
    def available_reference_targets(cls) -> List[str]:
        return sorted(cls.TARGET_VALIDATED_APTAMERS)

    @classmethod
    def _prepare_reference_sequences(cls, refs: Sequence[str]) -> List[str]:
        seqs = []
        for seq in refs:
            seqs.extend(cls._expand_reference_variants(seq))
        return _ordered_unique(seqs)

    @staticmethod
    def _atom_element_from_pdb(line: str) -> str:
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if element:
            return element[:2]
        atom = line[12:16].strip()
        atom = atom[1:] if atom and atom[0].isdigit() else atom
        return (atom[:1] or "C").upper()

    @staticmethod
    def _atom_charge(resname: str, atom: str, element: str, is_rna: bool) -> float:
        a = atom.upper()
        r = resname.upper()
        e = element.upper()

        if is_rna:
            if a == "P":
                return 1.5
            if a in {"OP1", "OP2", "O1P", "O2P"}:
                return -0.8
            if e == "O":
                return -0.2
            if e == "N":
                return -0.1
            return 0.0

        if r in {"ASP", "GLU"} and e == "O":
            return -0.6
        if r == "LYS" and a == "NZ":
            return 1.0
        if r == "ARG" and a in {"NE", "NH1", "NH2"}:
            return 0.5
        if r in {"HIS", "HIE", "HID", "HIP"} and a in {"ND1", "NE2"}:
            return 0.2
        return 0.0

    @classmethod
    def _iter_pdb_atoms(cls, structure_path: Path) -> Iterator[Tuple[str, str, str, str, float, float, float]]:
        with structure_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                    continue
                atom = line[12:16].strip()
                resname = line[17:20].strip().upper()
                chain_id = line[21].strip() if len(line) > 21 else ""
                element = cls._atom_element_from_pdb(line)
                if element == "H":
                    continue
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except Exception:
                    continue
                yield chain_id, resname, atom, element, x, y, z

    @staticmethod
    def _iter_mmcif_atoms(structure_path: Path) -> Iterator[Tuple[str, str, str, str, float, float, float]]:
        try:
            import gemmi  # type: ignore
        except Exception:
            yield from ApproxHADDOCKScorePredictor._iter_mmcif_atoms_fallback(structure_path)
            return

        structure = gemmi.read_structure(str(structure_path))
        for model in structure:
            for chain in model:
                chain_id = str(chain.name).strip()
                for residue in chain:
                    resname = str(residue.name).strip().upper()
                    for atom in residue:
                        element = str(atom.element.name).strip().upper()
                        if element == "H":
                            continue
                        pos = atom.pos
                        yield chain_id, resname, str(atom.name).strip(), element, float(pos.x), float(pos.y), float(pos.z)

    @staticmethod
    def _iter_mmcif_atoms_fallback(structure_path: Path) -> Iterator[Tuple[str, str, str, str, float, float, float]]:
        # Boltz mmCIF outputs place atom records in one `_atom_site` loop, which
        # is simple enough to parse without extra dependencies.
        with structure_path.open("r", encoding="utf-8", errors="ignore") as handle:
            lines = iter(handle)
            for line in lines:
                if line.strip() != "loop_":
                    continue

                headers = []
                for header_line in lines:
                    stripped = header_line.strip()
                    if stripped.startswith("_atom_site."):
                        headers.append(stripped)
                        continue
                    if headers:
                        pending = header_line
                        break
                    if stripped:
                        break
                else:
                    return

                if not headers:
                    continue

                idx = {name: i for i, name in enumerate(headers)}
                chain_idx = idx.get("_atom_site.auth_asym_id", idx.get("_atom_site.label_asym_id"))
                res_idx = idx.get("_atom_site.auth_comp_id", idx.get("_atom_site.label_comp_id"))
                atom_idx = idx.get("_atom_site.auth_atom_id", idx.get("_atom_site.label_atom_id"))
                elem_idx = idx.get("_atom_site.type_symbol")
                x_idx = idx.get("_atom_site.Cartn_x")
                y_idx = idx.get("_atom_site.Cartn_y")
                z_idx = idx.get("_atom_site.Cartn_z")
                required = [chain_idx, res_idx, atom_idx, elem_idx, x_idx, y_idx, z_idx]
                if any(v is None for v in required):
                    raise RuntimeError(f"mmCIF atom loop is missing required _atom_site fields: {structure_path}")

                row_line = pending
                while True:
                    stripped = row_line.strip()
                    if not stripped or stripped == "#" or stripped == "loop_" or stripped.startswith(("data_", "save_")):
                        break
                    row = shlex.split(stripped)
                    if len(row) >= len(headers):
                        element = row[elem_idx].upper()
                        if element != "H":
                            yield (
                                row[chain_idx],
                                row[res_idx].upper(),
                                row[atom_idx],
                                element,
                                float(row[x_idx]),
                                float(row[y_idx]),
                                float(row[z_idx]),
                            )
                    try:
                        row_line = next(lines)
                    except StopIteration:
                        return
                return

        raise RuntimeError(f"No _atom_site loop found in mmCIF file: {structure_path}")

    def _iter_structure_atoms(self, structure_path: Path) -> Iterator[Tuple[str, str, str, str, float, float, float]]:
        suffix = structure_path.suffix.lower()
        if suffix == ".pdb":
            return self._iter_pdb_atoms(structure_path)
        if suffix in {".cif", ".mmcif"}:
            return self._iter_mmcif_atoms(structure_path)
        raise ValueError(f"Unsupported structure format `{structure_path.suffix}`: {structure_path}")

    def _is_rna_atom(self, chain_id: str, resname: str, atom_name: str) -> bool:
        if self.rna_chain_ids:
            return chain_id in self.rna_chain_ids
        if self.protein_chain_ids and chain_id in self.protein_chain_ids:
            return False
        if resname in self._RNA_RESNAMES:
            return True
        if atom_name.upper() == "P" or atom_name.upper().startswith("OP"):
            return True
        return False

    def _make_mol(self, records: List[Tuple[str, str, str, str, float, float, float]], is_rna: bool) -> _Mol:
        coords = []
        radii = []
        charges = []
        hydrophobic = []
        for _chain_id, resname, atom_name, element, x, y, z in records:
            coords.append((x, y, z))
            radii.append(self._VDW_RADII.get(element.upper(), 1.7))
            charges.append(self._atom_charge(resname, atom_name, element, is_rna))
            hydrophobic.append(1.0 if element.upper() in {"C", "S"} else 0.0)

        if not coords:
            raise RuntimeError("No valid atoms were collected for the requested complex partition.")

        arr = np.asarray(coords, dtype=np.float32)
        return _Mol(
            coords=arr,
            radii=np.asarray(radii, dtype=np.float32),
            charges=np.asarray(charges, dtype=np.float32),
            hydrophobic=np.asarray(hydrophobic, dtype=np.float32),
            center=np.mean(arr, axis=0),
            atom_count=int(len(arr)),
        )

    def _load_complex_mols(self, structure_path: Path) -> Tuple[_Mol, _Mol]:
        # Split a Boltz-predicted complex into protein and RNA atom clouds.
        protein_records: List[Tuple[str, str, str, str, float, float, float]] = []
        rna_records: List[Tuple[str, str, str, str, float, float, float]] = []

        for chain_id, resname, atom_name, element, x, y, z in self._iter_structure_atoms(structure_path):
            if self.protein_chain_ids and self.rna_chain_ids:
                if chain_id in self.protein_chain_ids:
                    protein_records.append((chain_id, resname, atom_name, element, x, y, z))
                    continue
                if chain_id in self.rna_chain_ids:
                    rna_records.append((chain_id, resname, atom_name, element, x, y, z))
                    continue
                continue

            if self.protein_chain_ids:
                if chain_id in self.protein_chain_ids:
                    protein_records.append((chain_id, resname, atom_name, element, x, y, z))
                elif self._is_rna_atom(chain_id, resname, atom_name):
                    rna_records.append((chain_id, resname, atom_name, element, x, y, z))
                continue

            if self.rna_chain_ids:
                if chain_id in self.rna_chain_ids:
                    rna_records.append((chain_id, resname, atom_name, element, x, y, z))
                else:
                    protein_records.append((chain_id, resname, atom_name, element, x, y, z))
                continue

            if self._is_rna_atom(chain_id, resname, atom_name):
                rna_records.append((chain_id, resname, atom_name, element, x, y, z))
            else:
                protein_records.append((chain_id, resname, atom_name, element, x, y, z))

        if not protein_records:
            raise RuntimeError(
                f"No protein atoms found in {structure_path}. "
                f"protein_chain_ids={sorted(self.protein_chain_ids) or 'auto'}"
            )
        if not rna_records:
            raise RuntimeError(
                f"No RNA atoms found in {structure_path}. "
                f"rna_chain_ids={sorted(self.rna_chain_ids) or 'auto'}"
            )

        return self._make_mol(protein_records, is_rna=False), self._make_mol(rna_records, is_rna=True)

    def _pose_terms(self, lig: _Mol, rec: _Mol) -> Tuple[float, float, float, float]:
        # These are lightweight surrogates of the HADDOCK energy terms computed
        # directly on the realized Boltz interface instead of sampled docking poses.
        d = lig.coords[:, None, :] - rec.coords[None, :, :]
        r2 = np.sum(d * d, axis=2, dtype=np.float32)
        r = np.sqrt(np.maximum(r2, 1e-6), dtype=np.float32)

        mask = r < max(10.0, self.contact_cutoff + 2.0)
        if not np.any(mask):
            return 0.0, 0.0, 0.0, 0.0

        rr = r[mask]
        li, ri = np.where(mask)
        sigma = lig.radii[li] + rec.radii[ri]
        delta = rr - sigma

        rep = np.square(np.clip(-delta, 0.0, None), dtype=np.float32)
        att = np.exp(-np.square(delta - 1.0, dtype=np.float32) / 4.0, dtype=np.float32)
        evdw = float(np.sum(1.2 * rep - 0.2 * att, dtype=np.float32))

        q = lig.charges[li] * rec.charges[ri]
        eelec = float(np.sum((332.0 * q) / np.maximum(rr * rr, 2.0), dtype=np.float32))
        eelec *= self.electrostatic_scale

        in_contact = rr < self.contact_cutoff
        c_li = li[in_contact]
        c_ri = ri[in_contact]
        n_lig = int(np.unique(c_li).size)
        n_rec = int(np.unique(c_ri).size)
        bsa = float(n_lig + n_rec) * self.bsa_atom_area

        hydro = lig.hydrophobic[c_li] * rec.hydrophobic[c_ri]
        edesol = float(-0.12 * np.sum(hydro, dtype=np.float32))

        return evdw, eelec, edesol, bsa

    def _stage_weights(self, stage: str) -> dict:
        w = dict(self._STAGE_WEIGHTS[stage])
        if self.na_desolvation_zero:
            w["edesol"] = 0.0
        return w

    def _reference_bonus(self, seq: str) -> float:
        if not self.reference_kmers:
            return 0.0
        q = _kmer_set(seq, 3)
        if not q:
            return 0.0

        best = 0.0
        for rk in self.reference_kmers:
            if not rk:
                continue
            inter = len(q & rk)
            union = len(q | rk)
            if union > 0:
                best = max(best, inter / union)
        return float(best)

    def _estimate_eair(self, ref_bonus: float) -> float:
        if not self.use_reference_as_air or not self.reference_kmers:
            return 0.0
        bonus = float(np.clip(ref_bonus, 0.0, 1.0))
        return self.eair_base_penalty * (1.0 - bonus)

    def _haddock_stage_score(
        self,
        stage: str,
        evdw: float,
        eelec: float,
        edesol: float,
        eair: float,
        bsa: float,
    ) -> float:
        w = self._stage_weights(stage)
        return (
            w["evdw"] * evdw
            + w["eelec"] * eelec
            + w["edesol"] * edesol
            + w["eair"] * eair
            + w["bsa"] * bsa
        )

    def _selected_stage_score(
        self,
        evdw: float,
        eelec: float,
        edesol: float,
        eair: float,
        bsa: float,
    ) -> Tuple[float, dict]:
        stage_scores = {
            stage: self._haddock_stage_score(stage, evdw, eelec, edesol, eair, bsa)
            for stage in ("it0", "it1", "water")
        }
        if self.score_stage == "all":
            score = sum(self._STAGE_BLEND[stage] * stage_scores[stage] for stage in ("it0", "it1", "water"))
            return float(score), stage_scores
        return float(stage_scores[self.score_stage]), stage_scores

    def score_complex_file(
        self,
        structure_path: Union[str, Path],
        sequence: str = "",
        return_details: bool = False,
    ):
        # Score one already predicted complex structure. This is the entry point
        # used by Boltz2ScorePredictor during reward evaluation.
        structure_path = self._resolve_path(structure_path, Path.cwd())
        if not structure_path.exists():
            raise FileNotFoundError(f"Predicted complex structure not found: {structure_path}")

        rec, lig = self._load_complex_mols(structure_path)
        clean_seq = _clean_seq(sequence)
        ref_bonus = self._reference_bonus(clean_seq)
        eair = self._estimate_eair(ref_bonus)
        evdw, eelec, edesol, bsa = self._pose_terms(lig, rec)
        raw_score, stage_scores = self._selected_stage_score(evdw, eelec, edesol, eair, bsa)
        has_interface_contact = bool(bsa > 0.0)

        logistic = _sigmoid(-raw_score / self.score_temperature)
        if not has_interface_contact:
            reward_score = 0.0
            mix = 0.0
        elif self.use_reference_as_air:
            mix = logistic
            reward_score = float(np.clip(mix, 0.0, 1.0))
        else:
            w = float(np.clip(self.reference_bonus_weight, 0.0, 1.0))
            mix = (1.0 - w) * logistic + w * ref_bonus
            reward_score = float(np.clip(mix, 0.0, 1.0))

        details = {
            "approx_haddock_score": float(raw_score),
            "reward_score": reward_score,
            "score_stage": self.score_stage,
            "stage_scores": stage_scores,
            "has_interface_contact": has_interface_contact,
            "status": "ok" if has_interface_contact else "no_contact",
            "evdw": float(evdw),
            "eelec": float(eelec),
            "edesol": float(edesol),
            "eair": float(eair),
            "bsa": float(bsa),
            "reference_bonus": float(ref_bonus),
            "structure_path": str(structure_path),
            "protein_chain_ids": sorted(self.protein_chain_ids),
            "rna_chain_ids": sorted(self.rna_chain_ids),
            "protein_atom_count": int(rec.atom_count),
            "rna_atom_count": int(lig.atom_count),
        }
        if self.verbose:
            print(
                f"[ApproxHADDOCK] structure={structure_path.name} "
                f"score={raw_score:.3f} reward={reward_score:.3f} "
                f"status={details['status']} "
                f"evdw={evdw:.3f} eelec={eelec:.3f} edesol={edesol:.3f} "
                f"eair={eair:.3f} bsa={bsa:.3f} stage_scores={stage_scores}"
            )

        if return_details:
            return reward_score, details
        return reward_score


ApproxHADDOCKRescorer = ApproxHADDOCKScorePredictor
