import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import random
import re
# import RNA
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


from utils.chem_utils import sentence2utr, gc_content_score, is_valid_rna_sequence
from utils.docking.boltz2_predictor import Boltz2ScorePredictor


RNA_RE = re.compile(r"^[ACGU]+$")
RNA_ALPHABET = ("A", "C", "G", "U")


def clean_rna_sequence(text: str) -> str:
    seq = sentence2utr(str(text or "")).upper().replace("T", "U")
    return "".join(ch for ch in seq if ch in RNA_ALPHABET)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_confidence(value: float) -> float:
    x = float(value or 0.0)
    if x > 1.5:
        x /= 100.0
    return clamp01(x)


def ordered_unique(items: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def preview_seq(seq: str, head: int = 24, tail: int = 12) -> str:
    seq = str(seq or "")
    if len(seq) <= head + tail:
        return seq
    return f"{seq[:head]}...{seq[-tail:]}"


@dataclass
class Candidate:
    sequence: str
    fitness: float
    details: Dict[str, float]


# ===== GENERATION-VISUALIZATION-BEGIN =====
# 删除本区块、run() 中同名 BEGIN/END 区块以及 build_parser() 中同名区块，
# 即可完整移除“逐代 fitness 收敛曲线 + 蛋白结合位点 contact map”功能。
class GenerationVisualizer:
    """Incrementally persist per-generation fitness and protein contacts."""

    def __init__(self, output_dir: str, args):
        self.output_dir = os.path.abspath(output_dir)
        self.scope = str(getattr(args, "tracking_scope", "best"))
        self.cutoff = float(getattr(args, "contact_cutoff", 4.0))
        self.rna_chains = self._parse_chain_ids(getattr(args, "boltz_rna_chain_ids", "R"))
        self.protein_chains = self._parse_chain_ids(getattr(args, "boltz_protein_chain_ids", "A"))
        self.fitness_rows = []
        self.contact_rows = []
        self._residue_order = []
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _parse_chain_ids(value) -> Set[str]:
        return {item.strip() for item in str(value or "").split(",") if item.strip()}

    @staticmethod
    def _structure_path(candidate: Candidate) -> Optional[str]:
        path = candidate.details.get("predicted_structure_path")
        return os.path.abspath(str(path)) if path else None

    @staticmethod
    def _residue_key(chain_id: str, residue) -> Tuple[str, int, str, str]:
        _hetero, number, insertion = residue.id
        return (str(chain_id), int(number), str(insertion or "").strip(), str(residue.resname).strip())

    @staticmethod
    def _residue_label(key: Tuple[str, int, str, str]) -> str:
        chain_id, number, insertion, residue_name = key
        return f"{chain_id}:{residue_name}{number}{insertion}"

    @staticmethod
    def _heavy_atoms(residue):
        return [
            atom
            for atom in residue.get_atoms()
            if str(getattr(atom, "element", "") or "").strip().upper() not in {"H", "D"}
        ]

    def _read_contacts(self, structure_path: str):
        from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser

        suffix = os.path.splitext(structure_path)[1].lower()
        parser = PDBParser(QUIET=True) if suffix == ".pdb" else MMCIFParser(QUIET=True)
        structure = parser.get_structure("boltz_complex", structure_path)
        model = next(structure.get_models())
        available_chains = {str(chain.id) for chain in model}
        missing_rna = sorted(self.rna_chains - available_chains)
        missing_protein = sorted(self.protein_chains - available_chains)
        if missing_rna or missing_protein:
            raise ValueError(
                f"chain mismatch: available={sorted(available_chains)}, "
                f"missing_rna={missing_rna}, missing_protein={missing_protein}"
            )

        rna_atoms = []
        for chain in model:
            if str(chain.id) in self.rna_chains:
                for residue in chain:
                    rna_atoms.extend(self._heavy_atoms(residue))
        if not rna_atoms:
            raise ValueError(f"no heavy atoms found in RNA chains {sorted(self.rna_chains)}")

        neighbor_search = NeighborSearch(rna_atoms)
        residue_keys = []
        contacted = set()
        for chain in model:
            chain_id = str(chain.id)
            if chain_id not in self.protein_chains:
                continue
            for residue in chain:
                if str(residue.id[0]).startswith("W"):
                    continue
                atoms = self._heavy_atoms(residue)
                if not atoms:
                    continue
                key = self._residue_key(chain_id, residue)
                residue_keys.append(key)
                if any(neighbor_search.search(atom.coord, self.cutoff, level="A") for atom in atoms):
                    contacted.add(key)
        if not residue_keys:
            raise ValueError(f"no residues found in protein chains {sorted(self.protein_chains)}")
        return residue_keys, contacted

    # ===== PAIRWISE-CONTACT-MAP-BEGIN =====
    # 标准 RNA×蛋白 contact map：每个方格对应一个 RNA 核苷酸/蛋白残基对。
    # 删除本区块和 record_generation() 中同名调用区块即可移除此功能。
    def _read_pairwise_contact_matrix(self, structure_path: str):
        import numpy as np
        from Bio.PDB import MMCIFParser, PDBParser

        suffix = os.path.splitext(structure_path)[1].lower()
        parser = PDBParser(QUIET=True) if suffix == ".pdb" else MMCIFParser(QUIET=True)
        structure = parser.get_structure("boltz_pairwise_complex", structure_path)
        model = next(structure.get_models())

        rna_residues = []
        protein_residues = []
        for chain in model:
            chain_id = str(chain.id)
            for residue in chain:
                if str(residue.id[0]).startswith("W") or not self._heavy_atoms(residue):
                    continue
                if chain_id in self.rna_chains:
                    rna_residues.append((chain_id, residue))
                elif chain_id in self.protein_chains:
                    protein_residues.append((chain_id, residue))

        if not rna_residues or not protein_residues:
            raise ValueError(
                f"pairwise map requires RNA chains {sorted(self.rna_chains)} and "
                f"protein chains {sorted(self.protein_chains)}"
            )

        contact_matrix = np.zeros((len(rna_residues), len(protein_residues)), dtype=np.uint8)
        distance_matrix = np.full(contact_matrix.shape, np.nan, dtype=float)
        for rna_index, (_rna_chain, rna_residue) in enumerate(rna_residues):
            rna_coordinates = np.asarray(
                [atom.coord for atom in self._heavy_atoms(rna_residue)],
                dtype=float,
            )
            for protein_index, (_protein_chain, protein_residue) in enumerate(protein_residues):
                protein_coordinates = np.asarray(
                    [atom.coord for atom in self._heavy_atoms(protein_residue)],
                    dtype=float,
                )
                deltas = rna_coordinates[:, None, :] - protein_coordinates[None, :, :]
                minimum_distance = float(np.sqrt(np.sum(deltas * deltas, axis=2)).min())
                distance_matrix[rna_index, protein_index] = minimum_distance
                contact_matrix[rna_index, protein_index] = int(minimum_distance <= self.cutoff)

        rna_labels = [
            self._residue_label(self._residue_key(chain_id, residue))
            for chain_id, residue in rna_residues
        ]
        protein_labels = [
            self._residue_label(self._residue_key(chain_id, residue))
            for chain_id, residue in protein_residues
        ]
        return contact_matrix, distance_matrix, rna_labels, protein_labels

    def _save_pairwise_contact_map(self, generation: int, candidate: Candidate) -> None:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        structure_path = self._structure_path(candidate)
        if not structure_path or not os.path.isfile(structure_path):
            raise FileNotFoundError(structure_path or "empty predicted_structure_path")

        matrix, distances, rna_labels, protein_labels = self._read_pairwise_contact_matrix(structure_path)
        pairwise_dir = os.path.join(self.output_dir, "ga_pairwise_contact_maps")
        os.makedirs(pairwise_dir, exist_ok=True)
        stem = f"ga_pairwise_contact_map_gen_{int(generation):03d}"

        width = min(30.0, max(12.0, len(protein_labels) * 0.12))
        height = max(5.5, len(rna_labels) * 0.12 + 2.4)
        figure, axis = plt.subplots(figsize=(width, height), facecolor="#F7F9FA")
        axis.pcolormesh(
            np.arange(len(protein_labels) + 1),
            np.arange(len(rna_labels) + 1),
            matrix,
            cmap=ListedColormap(["#E8EEF2", "#285F86"]),
            vmin=0,
            vmax=1,
            edgecolors="white",
            linewidth=0.35,
            shading="flat",
        )
        axis.set_aspect("equal")
        axis.invert_yaxis()
        x_step = max(1, int(math.ceil(len(protein_labels) / 45.0)))
        y_step = max(1, int(math.ceil(len(rna_labels) / 28.0)))
        x_ticks = list(range(0, len(protein_labels), x_step))
        y_ticks = list(range(0, len(rna_labels), y_step))
        axis.set_xticks([index + 0.5 for index in x_ticks])
        axis.set_xticklabels([protein_labels[index] for index in x_ticks], rotation=90, fontsize=7)
        axis.set_yticks([index + 0.5 for index in y_ticks])
        axis.set_yticklabels([rna_labels[index] for index in y_ticks], fontsize=7)
        axis.set(
            xlabel="Protein residue",
            ylabel="RNA nucleotide",
            title=(
                f"RNA-protein pairwise contact map — generation {generation} best "
                f"(cutoff <= {self.cutoff:g} A)"
            ),
        )
        axis.legend(
            handles=[
                Patch(facecolor="#E8EEF2", edgecolor="#D3DDE3", label="No contact"),
                Patch(facecolor="#285F86", edgecolor="#285F86", label=f"Contact <= {self.cutoff:g} A"),
            ],
            loc="upper right",
            frameon=False,
            ncol=2,
        )
        figure.tight_layout()
        figure.savefig(os.path.join(pairwise_dir, f"{stem}.png"), dpi=200, facecolor=figure.get_facecolor())
        plt.close(figure)

        contact_indices = np.argwhere(matrix == 1)
        with open(os.path.join(pairwise_dir, f"{stem}.csv"), "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "generation", "rna_residue", "protein_residue",
                    "minimum_heavy_atom_distance_A", "contact_cutoff_A",
                ],
            )
            writer.writeheader()
            for rna_index, protein_index in contact_indices:
                writer.writerow(
                    {
                        "generation": int(generation),
                        "rna_residue": rna_labels[int(rna_index)],
                        "protein_residue": protein_labels[int(protein_index)],
                        "minimum_heavy_atom_distance_A": float(distances[int(rna_index), int(protein_index)]),
                        "contact_cutoff_A": self.cutoff,
                    }
                )

        self._atomic_json(
            os.path.join(pairwise_dir, f"{stem}.json"),
            {
                "generation": int(generation),
                "sequence": candidate.sequence,
                "fitness": float(candidate.fitness),
                "contact_cutoff_A": self.cutoff,
                "rna_residue_count": len(rna_labels),
                "protein_residue_count": len(protein_labels),
                "contact_pair_count": int(matrix.sum()),
                "structure_path": structure_path,
            },
        )
    # ===== PAIRWISE-CONTACT-MAP-END =====

    def record_generation(self, generation: int, ranked: Sequence[Candidate]) -> None:
        selected = list(ranked if self.scope == "all" else ranked[:1])
        for rank, candidate in enumerate(selected, start=1):
            self.fitness_rows.append(
                {
                    "generation": int(generation),
                    "rank": int(rank),
                    "sequence": candidate.sequence,
                    "fitness": float(candidate.fitness),
                    "is_best": int(rank == 1),
                }
            )

        contact_counts = {}
        successful = 0
        errors = []
        for rank, candidate in enumerate(selected, start=1):
            structure_path = self._structure_path(candidate)
            if not structure_path or not os.path.isfile(structure_path):
                errors.append(f"rank {rank}: structure unavailable ({structure_path or 'empty path'})")
                continue
            try:
                residue_keys, contacted = self._read_contacts(structure_path)
                successful += 1
                for key in residue_keys:
                    if key not in self._residue_order:
                        self._residue_order.append(key)
                    contact_counts.setdefault(key, 0)
                for key in contacted:
                    contact_counts[key] = contact_counts.get(key, 0) + 1
            except Exception as exc:
                errors.append(f"rank {rank}: {type(exc).__name__}: {exc}")

        values = {
            key: float(count) / successful
            for key, count in contact_counts.items()
        } if successful else {}
        self.contact_rows.append(
            {
                "generation": int(generation),
                "scope": self.scope,
                "individuals_selected": len(selected),
                "structures_parsed": successful,
                "coverage": float(successful) / max(1, len(selected)),
                "values": values,
                "errors": errors,
            }
        )
        if errors:
            print(
                f"[GenerationVisualization] generation={generation}: parsed "
                f"{successful}/{len(selected)} structures; first_error={errors[0]}",
                flush=True,
            )

        # ===== PAIRWISE-CONTACT-MAP-BEGIN =====
        # 无论 tracking_scope 是 best 还是 all，每代都为当代最佳个体保存标准二维 contact map。
        if ranked:
            try:
                self._save_pairwise_contact_map(generation, ranked[0])
            except Exception as exc:
                print(
                    f"[PairwiseContactMap] generation={generation} warning: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        # ===== PAIRWISE-CONTACT-MAP-END =====

        self._save_all()

    @staticmethod
    def _atomic_json(path: str, payload) -> None:
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    def _save_fitness_csv(self) -> None:
        path = os.path.join(self.output_dir, "ga_fitness_by_generation.csv")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            fields = ["generation", "rank", "sequence", "fitness", "is_best"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.fitness_rows)

    def _save_contact_csv(self) -> None:
        path = os.path.join(self.output_dir, "ga_protein_contacts_by_generation.csv")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            fields = [
                "generation", "scope", "protein_residue", "contact_value",
                "individuals_selected", "structures_parsed", "coverage", "cutoff_angstrom",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in self.contact_rows:
                for key in self._residue_order:
                    writer.writerow(
                        {
                            "generation": row["generation"],
                            "scope": row["scope"],
                            "protein_residue": self._residue_label(key),
                            "contact_value": row["values"].get(key, ""),
                            "individuals_selected": row["individuals_selected"],
                            "structures_parsed": row["structures_parsed"],
                            "coverage": row["coverage"],
                            "cutoff_angstrom": self.cutoff,
                        }
                    )

    def _plot_fitness(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        generations = sorted({row["generation"] for row in self.fitness_rows})
        grouped = {
            generation: [row["fitness"] for row in self.fitness_rows if row["generation"] == generation]
            for generation in generations
        }
        best = [max(grouped[generation]) for generation in generations]
        mean = [sum(grouped[generation]) / len(grouped[generation]) for generation in generations]
        running_best = []
        for value in best:
            running_best.append(max(value, running_best[-1] if running_best else value))
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        if self.scope == "all":
            minima = [min(grouped[generation]) for generation in generations]
            maxima = [max(grouped[generation]) for generation in generations]
            ax.fill_between(generations, minima, maxima, alpha=0.16, color="#4c78a8", label="population range")
            ax.plot(generations, mean, marker="o", markersize=3, color="#72b7b2", label="population mean")
        ax.plot(generations, best, marker="o", markersize=4, color="#f58518", label="generation best")
        ax.plot(generations, running_best, linewidth=2, color="#e45756", label="running best")
        ax.set(xlabel="Generation", ylabel="Fitness", title=f"GA fitness convergence (scope={self.scope})")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "ga_fitness_convergence.png"), dpi=180)
        plt.close(fig)

    def _plot_contacts(self) -> None:
        if not self._residue_order or not self.contact_rows:
            return
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        matrix = np.full((len(self.contact_rows), len(self._residue_order)), np.nan, dtype=float)
        for row_index, row in enumerate(self.contact_rows):
            if row["structures_parsed"]:
                for column_index, key in enumerate(self._residue_order):
                    matrix[row_index, column_index] = row["values"].get(key, 0.0)
        width = min(24.0, max(9.0, len(self._residue_order) * 0.08))
        height = min(14.0, max(4.5, len(self.contact_rows) * 0.28))
        fig, ax = plt.subplots(figsize=(width, height))
        contact_cmap = LinearSegmentedColormap.from_list(
            "contact_blue_red",
            ["#3B78A3", "#F06F61"],
        )
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=contact_cmap, vmin=0.0, vmax=1.0)
        step = max(1, int(math.ceil(len(self._residue_order) / 45.0)))
        tick_indices = list(range(0, len(self._residue_order), step))
        ax.set_xticks(tick_indices)
        ax.set_xticklabels([self._residue_label(self._residue_order[i]) for i in tick_indices], rotation=90, fontsize=7)
        ax.set_yticks(range(len(self.contact_rows)))
        ax.set_yticklabels([row["generation"] for row in self.contact_rows])
        ax.set(xlabel="Protein residue", ylabel="Generation", title=f"RNA-protein contact map (scope={self.scope}, cutoff={self.cutoff:g} Å)")
        colorbar = fig.colorbar(image, ax=ax, pad=0.01)
        colorbar.set_label("Contact proportion" if self.scope == "all" else "Contact (0/1)")
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "ga_protein_contact_map.png"), dpi=180)
        plt.close(fig)

    def _save_all(self) -> None:
        self._save_fitness_csv()
        self._save_contact_csv()
        payload = {
            "scope": self.scope,
            "contact_definition": f"any heavy-atom RNA/protein distance <= {self.cutoff:g} angstrom",
            "rna_chain_ids": sorted(self.rna_chains),
            "protein_chain_ids": sorted(self.protein_chains),
            "fitness_records": self.fitness_rows,
            "contact_generations": [
                {
                    **{key: value for key, value in row.items() if key != "values"},
                    "residue_contacts": {self._residue_label(key): value for key, value in row["values"].items()},
                }
                for row in self.contact_rows
            ],
        }
        self._atomic_json(os.path.join(self.output_dir, "ga_generation_visualization.json"), payload)
        try:
            self._plot_fitness()
            self._plot_contacts()
        except Exception as exc:
            print(f"[GenerationVisualization] plotting warning: {type(exc).__name__}: {exc}", flush=True)
# ===== GENERATION-VISUALIZATION-END =====


_WORKER_SCORER = None


def _build_worker_args(base_args, worker_visible_devices: str, worker_idx: int):
    worker_args = argparse.Namespace(**vars(base_args))
    worker_args.output_dir = os.path.join(base_args.output_dir, f"worker_{worker_idx:02d}")
    worker_args.boltz_output_root = os.path.join(base_args.boltz_output_root, f"worker_{worker_idx:02d}")
    worker_args.boltz_verbose = False
    return worker_args


def _worker_init(base_args, worker_visible_devices_list: Sequence[str]):
    global _WORKER_SCORER
    identity = mp.current_process()._identity
    worker_idx = int(identity[0]) - 1 if identity else 0
    if worker_visible_devices_list:
        visible = worker_visible_devices_list[worker_idx % len(worker_visible_devices_list)]
    else:
        visible = str(getattr(base_args, "boltz_visible_devices", "") or "")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    worker_args = _build_worker_args(base_args, visible, worker_idx)
    predictor = build_predictor(worker_args)
    _WORKER_SCORER = SequenceScorer(predictor, worker_args)


def _worker_eval_sequence(sequence: str) -> Candidate:
    if _WORKER_SCORER is None:
        raise RuntimeError("Worker scorer is not initialized.")
    return _WORKER_SCORER.evaluate(sequence, force_recompute=False, update_cache=True)


class SequenceScorer:
    def __init__(self, predictor: Boltz2ScorePredictor, args):
        self.predictor = predictor
        self.args = args
        self.cache: Dict[str, Candidate] = {}

    @staticmethod
    def _weighted_mean(components, fallback):
        total = sum(max(0.0, weight) for _name, _value, weight in components)
        if total <= 0:
            return float(fallback)
        return sum(value * max(0.0, weight) for _name, value, weight in components) / total

    # ===== ABLATION-BEGIN (消融实验开关) =====
    # fitness 五分量 = interface(approx-HADDOCK) / gc / mfe / iptm / plddt。
    # 原理：仅对传入 _weighted_mean 的权重做掩码（置 0 = 去掉该项），
    # 剩余参与项做“等量增幅”：每个保留权重加上相同增量 (1-sum)/k，使权重总和回到 1，
    # 避免消融后总权重小于 1 导致 fitness 被整体压低。与原逻辑无副作用。
    @staticmethod
    def _ablation_weights(ablation_mode, w_haddock, w_gc, w_mfe, w_iptm, w_plddt):
        mode = str(ablation_mode or "full")
        masks = {
            "full": (w_haddock, w_gc, w_mfe, w_iptm, w_plddt),
            "no_interface": (0.0, w_gc, w_mfe, w_iptm, w_plddt),
            "no_confidence": (w_haddock, w_gc, w_mfe, 0.0, 0.0),
            "no_reg": (w_haddock, 0.0, 0.0, w_iptm, w_plddt),
            "only_haddock": (w_haddock, 0.0, 0.0, 0.0, 0.0),
            "only_confidence": (0.0, 0.0, 0.0, w_iptm, w_plddt),
            "only_reg": (0.0, w_gc, w_mfe, 0.0, 0.0),
        }
        masked = masks.get(mode, masks["full"])
        kept = [w for w in masked if w > 0.0]
        if not kept:
            return masked
        add = (1.0 - sum(kept)) / len(kept)
        return tuple(w + add if w > 0.0 else 0.0 for w in masked)
    # ===== ABLATION-END =====
    
    @staticmethod
    def _rnafold_mfe(seq: str):
        try:
            import RNA

            seq = seq.strip().upper().replace("T", "U")
            if not seq:
                return None

            _structure, mfe = RNA.fold(seq)
            return float(mfe)
        except Exception:
            return None

    # def _rnafold_mfe(seq: str):
    #     try:
    #         proc = subprocess.run(
    #             ["RNAfold", "--noPS"],
    #             input=f"{seq.strip().upper().replace('T', 'U')}\n",
    #             text=True,
    #             capture_output=True,
    #             timeout=15,
    #             check=False,
    #         )
    #         if proc.returncode != 0:
    #             return None

    #         lines = (proc.stdout or "").strip().splitlines()
    #         if len(lines) < 2:
    #             return None

    #         m = re.search(r"\(\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*$", lines[1])
    #         return float(m.group(1)) if m else None
    #     except Exception:
    #         return None

    def _nussinov_mfe_estimate(self, seq: str):
        s = seq.upper().replace("T", "U")
        n = len(s)
        if n == 0:
            return 0.0
        pair_ok = lambda a, b: (a == "A" and b == "U") or (a == "U" and b == "A") or (a == "G" and b == "C") or (
            a == "C" and b == "G"
        ) or (a == "G" and b == "U") or (a == "U" and b == "G")
        dp = [[0] * n for _ in range(n)]
        for l in range(1, n):
            for i in range(0, n - l):
                j = i + l
                v = max(dp[i + 1][j], dp[i][j - 1])
                if pair_ok(s[i], s[j]):
                    v = max(v, dp[i + 1][j - 1] + 1)
                for k in range(i + 1, j):
                    v = max(v, dp[i][k] + dp[k + 1][j])
                dp[i][j] = v
        max_pairs = dp[0][n - 1]
        return -2.0 * max_pairs

    def _compute_mfe(self, seq: str):
        mfe = self._rnafold_mfe(seq)
        if mfe is not None:
            return mfe
        return self._nussinov_mfe_estimate(seq)

    def _drop_predictor_cache_for_sequence(self, sequence: str):
        # 末代重复评测时必须强制清掉 predictor 的序列级缓存，否则“重复评测”会变成重复读缓存。
        target_len = max(1, int(self.args.score_target_len))
        crop_mode = str(self.args.score_crop_mode)
        keys = [sequence]
        try:
            windows, _, _ = self.predictor._get_windows(sequence, target_len, crop_mode)
            keys = ordered_unique([clean_rna_sequence(x) for x in windows] + [sequence])
        except Exception:
            keys = [sequence]
        for cache_name in ("_raw_score_cache", "_raw_metrics_cache", "_error_cache", "_sequence_run_info"):
            cache_obj = getattr(self.predictor, cache_name, None)
            if isinstance(cache_obj, dict):
                for key in keys:
                    cache_obj.pop(key, None)

    def evaluate(self, sequence: str, force_recompute: bool = False, update_cache: bool = True) -> Candidate:
        seq = clean_rna_sequence(sequence)
        if not force_recompute and seq in self.cache:
            return self.cache[seq]

        invalid = Candidate(
            sequence=seq,
            fitness=-1e9,
            details={
                "fitness": -1e9,
                "valid": 0.0,
                "error": 1.0,
            },
        )
        if not seq or not RNA_RE.fullmatch(seq) or not is_valid_rna_sequence(seq):
            print(
                f"[EvalError] invalid RNA sequence: len={len(seq)} seq={preview_seq(seq)}",
                flush=True,
            )
            if update_cache:
                self.cache[seq] = invalid
            return invalid

        try:
            if force_recompute:
                self._drop_predictor_cache_for_sequence(seq)
            pred_score, pred_details = self.predictor.predict(
                seq,
                target_len=self.args.score_target_len,
                crop_mode=self.args.score_crop_mode,
                return_details=True,
            )
        except Exception as exc:
            invalid.details["error_message"] = str(exc)
            print(
                f"[EvalError] predictor failed: {type(exc).__name__}: {exc}\n"
                f"  sequence_len={len(seq)} sequence={preview_seq(seq)}",
                flush=True,
            )
            if update_cache:
                self.cache[seq] = invalid
            return invalid

        reward_seq = pred_details.get("selected_window", seq) or seq
        seq_len = max(1, len(reward_seq))
        complex_plddt = float(pred_details.get("complex_plddt", 0.0) or 0.0)
        iptm = float(pred_details.get("iptm", 0.0) or 0.0)
        gc_ratio = (reward_seq.count("G") + reward_seq.count("C")) / seq_len
        gc_score = gc_content_score(reward_seq)
        try:
            mfe_val = float(self._compute_mfe(reward_seq) or 0.0)
        except Exception:
            mfe_val = 0.0
        mfe_per_nt = abs(mfe_val) / seq_len
        mfe_score = 1.0 - math.exp(-mfe_per_nt)

        haddock_reward_raw = pred_details.get("approx_haddock_reward")
        haddock_score_raw = pred_details.get("approx_haddock_score")
        haddock_status = pred_details.get("haddock_status", "disabled")
        haddock_reward = float(haddock_reward_raw) if haddock_reward_raw is not None else float(pred_score)
        # haddock_norm = haddock_reward / seq_len

        reward_haddock_weight = float(getattr(self.predictor, "reward_haddock_weight", 0.6))
        reward_gc_weight = float(getattr(self.predictor, "reward_gc_weight", 0.15))
        reward_mfe_weight = float(getattr(self.predictor, "reward_mfe_weight", 0.15))
        reward_iptm_weight = float(getattr(self.predictor, "reward_iptm_weight", 0.05))
        reward_plddt_weight = float(getattr(self.predictor, "reward_plddt_weight", 0.05))


        # ===== ABLATION-BEGIN (消融实验开关) =====
        ablation_mode = str(getattr(self.args, "ablation", "full") or "full")
        (w_haddock, w_gc, w_mfe, w_iptm, w_plddt) = self._ablation_weights(
            ablation_mode,
            reward_haddock_weight,
            reward_gc_weight,
            reward_mfe_weight,
            reward_iptm_weight,
            reward_plddt_weight,
        )
        # ===== ABLATION-END =====

        # components = [
        #     ("haddock_reward", haddock_reward, reward_haddock_weight),
        #     ("gc", gc_score, reward_gc_weight),
        #     ("mfe", mfe_score, reward_mfe_weight),
        #     ("iptm", iptm, reward_iptm_weight),
        #     ("plddt", complex_plddt, reward_plddt_weight),
        # ]
        # fitness = float(self._weighted_mean(components, fallback=haddock_reward))
        components = [
            ("haddock_reward", haddock_reward, w_haddock),
            ("gc", gc_score, w_gc),
            ("mfe", mfe_score, w_mfe),
            ("iptm", iptm, w_iptm),
            ("plddt", complex_plddt, w_plddt),
        ]
        fitness = float(self._weighted_mean(components, fallback=haddock_reward))

        details = {
            "fitness": float(fitness),
            "valid": 1.0,
            "pred_score": float(pred_score),
            "iptm": float(iptm),
            "complex_plddt": float(complex_plddt),
            "reward_seq": reward_seq,
            "length": float(seq_len),
            "selected_start": float(pred_details.get("selected_start", 0) or 0),
            "n_windows": float(pred_details.get("n_windows", 1) or 1),
            "score_max": float(pred_details.get("score_max", pred_score) or pred_score),
            "score_mean": float(pred_details.get("score_mean", pred_score) or pred_score),
            "gc_ratio": float(gc_ratio),
            "gc_score": float(gc_score),
            "mfe": float(mfe_val),
            "mfe_per_nt": float(mfe_per_nt),
            "mfe_score": float(mfe_score),
            "approx_haddock_reward": float(haddock_reward),
            # "approx_haddock_norm": float(haddock_norm),
            "approx_haddock_score": float(haddock_score_raw) if haddock_score_raw is not None else None,
            "haddock_status": haddock_status,
            "predicted_structure_path": pred_details.get("predicted_structure_path"),
            "reward_haddock_weight": float(reward_haddock_weight),
            "reward_gc_weight": float(reward_gc_weight),
            "reward_mfe_weight": float(reward_mfe_weight),
            "reward_iptm_weight": float(reward_iptm_weight),
            "reward_plddt_weight": float(reward_plddt_weight),
            "ablation": ablation_mode,

            #add
            "effective_reward_haddock_weight": float(w_haddock),
            "effective_reward_gc_weight": float(w_gc),
            "effective_reward_mfe_weight": float(w_mfe),
            "effective_reward_iptm_weight": float(w_iptm),
            "effective_reward_plddt_weight": float(w_plddt),
        }
        details.update({
            key: pred_details[key]
            for key in (
                "approx_haddock_stage",
                "approx_haddock_stage_scores",
                "approx_haddock_evdw",
                "approx_haddock_eelec",
                "approx_haddock_edesol",
                "approx_haddock_eair",
                "approx_haddock_bsa",
                "approx_haddock_reference_bonus",
                "approx_haddock_error",
            )
            if key in pred_details
        })
        candidate = Candidate(sequence=seq, fitness=float(fitness), details=details)
        if update_cache:
            self.cache[seq] = candidate
        return candidate

    def evaluate_repeated(self, sequence: str, repeats: int) -> Candidate:
        # 尾段代际稳定性评估：同一序列重复跑 Boltz，多次结果求均值，减少单次噪声对保留策略的影响。
        seq = clean_rna_sequence(sequence)
        repeats = max(1, int(repeats))
        samples = [self.evaluate(seq, force_recompute=True, update_cache=False) for _ in range(repeats)]
        scores = [float(c.fitness) for c in samples]
        iptms = [float(c.details.get("iptm", 0.0)) for c in samples]
        plddts = [float(c.details.get("complex_plddt", 0.0)) for c in samples]
        mean_score = float(sum(scores) / len(scores))
        score_std = float(math.sqrt(sum((x - mean_score) ** 2 for x in scores) / len(scores)))
        details = dict(samples[-1].details)
        details.update(
            {
                "fitness": mean_score,
                "pred_score": mean_score,
                "iptm": float(sum(iptms) / len(iptms)),
                "complex_plddt": float(sum(plddts) / len(plddts)),
                "repeat_eval_count": float(repeats),
                "repeat_fitness_mean": mean_score,
                "repeat_fitness_std": score_std,
                "repeat_fitness_min": float(min(scores)),
                "repeat_fitness_max": float(max(scores)),
                "stability_rechecked": 1.0,
            }
        )
        candidate = Candidate(sequence=seq, fitness=mean_score, details=details)
        self.cache[seq] = candidate
        return candidate


class GeneticOptimizer:
    def __init__(self, scorer: SequenceScorer, args):
        self.scorer = scorer
        self.args = args
        self.rng = random.Random(int(args.seed))
        self.global_best: Dict[str, Candidate] = {}
        self.target_len = max(1, int(args.score_target_len))
        self.seed_max_len = 0
        total_generations = max(1, int(self.args.generations))
        tail_ratio = max(0.0, min(1.0, float(getattr(self.args, "stability_tail_ratio", 0.05))))
        tail_generations = max(1, int(math.ceil(total_generations * tail_ratio)))
        self.stability_tail_start = max(1, total_generations - tail_generations + 1)

        self.convergence_patience = max(0, int(getattr(args, "convergence_patience", 3)))
        self.convergence_tolerance = max(0.0, float(getattr(args, "convergence_tolerance", 1e-4)))
        self._convergence_best_fitness = -1e18
        self._convergence_no_improve_count = 0

    def _effective_max_len(self, fallback_len: int) -> int:
        explicit_max_len = int(self.args.max_len)
        if explicit_max_len > 0:
            return explicit_max_len
        if self.seed_max_len > 0:
            return self.seed_max_len
        return max(1, int(fallback_len))

    def _enforce_length_bounds(self, seq: str) -> str:
        """Return a cleaned sequence whose length is within the configured bounds."""
        seq = clean_rna_sequence(seq)
        min_len = int(self.args.min_len)
        max_len = self._effective_max_len(len(seq))
        if len(seq) > max_len:
            seq = seq[:max_len]
        if len(seq) < min_len:
            seq += self.random_sequence(min_len - len(seq))
        return seq

    def seed_population(self, seeds: Sequence[str]) -> List[str]:
        cleaned = ordered_unique(clean_rna_sequence(seq) for seq in seeds)
        cleaned = [seq for seq in cleaned if seq]
        if not cleaned:
            raise ValueError("No valid RNA sequences found in input file.")
        self.seed_max_len = max(len(seq) for seq in cleaned)

        min_len = int(self.args.min_len)
        max_len = self._effective_max_len(self.seed_max_len)
        eligible = [seq for seq in cleaned if min_len <= len(seq) <= max_len]
        seed_count = int(getattr(self.args, "seed_count", 0))
        source = eligible if eligible else cleaned
        if seed_count > 0:
            source = source[:seed_count]

        bounded = ordered_unique(self._enforce_length_bounds(seq) for seq in source)
        population_size = int(self.args.population_size)
        population = bounded[:population_size]
        while len(population) < population_size:
            parent = self.rng.choice(bounded)
            population.append(self.mutate(parent))
        return population

    def mutate(self, seq: str) -> str:
        seq = self._enforce_length_bounds(seq)

        bases = list(seq)
        changed = False
        sub_rate = float(self.args.substitution_rate)
        indel_rate = float(self.args.indel_rate)
        min_len = int(self.args.min_len)
        max_len = self._effective_max_len(len(bases))

        for i, base in enumerate(list(bases)):
            if self.rng.random() < sub_rate:
                choices = [x for x in RNA_ALPHABET if x != base]
                bases[i] = self.rng.choice(choices)
                changed = True

        if len(bases) > min_len and self.rng.random() < indel_rate:
            del bases[self.rng.randrange(len(bases))]
            changed = True

        if len(bases) < max_len and self.rng.random() < indel_rate:
            bases.insert(self.rng.randrange(len(bases) + 1), self.rng.choice(RNA_ALPHABET))
            changed = True

        if not changed:
            idx = self.rng.randrange(len(bases))
            choices = [x for x in RNA_ALPHABET if x != bases[idx]]
            bases[idx] = self.rng.choice(choices)

        if len(bases) < min_len:
            bases.extend(self.rng.choice(RNA_ALPHABET) for _ in range(min_len - len(bases)))
        if len(bases) > max_len:
            del bases[max_len:]
        return self._enforce_length_bounds("".join(bases))

    def crossover(self, a: str, b: str) -> str:
        a = clean_rna_sequence(a)
        b = clean_rna_sequence(b)
        if len(a) < 2 or len(b) < 2 or self.rng.random() >= float(self.args.crossover_rate):
            parent = a if self.rng.random() < 0.5 else b
            return self._enforce_length_bounds(parent)

        cut_a = self.rng.randrange(1, len(a))
        cut_b = self.rng.randrange(1, len(b))
        child = a[:cut_a] + b[cut_b:]
        if not child:
            child = a
        return self._enforce_length_bounds(child)

    def random_sequence(self, length: int) -> str:
        return "".join(self.rng.choice(RNA_ALPHABET) for _ in range(max(1, int(length))))

    def tournament_select(self, population: Sequence[str]) -> str:
        k = min(len(population), int(self.args.tournament_size))
        batch = self.rng.sample(list(population), k=k)
        return max(batch, key=lambda seq: self.scorer.evaluate(seq).fitness)

    def evaluate_population(self, population: Sequence[str], generation: int) -> List[Candidate]:
        min_len = int(self.args.min_len)
        max_len = self._effective_max_len(self.seed_max_len)
        invalid_lengths = [
            (len(clean_rna_sequence(seq)), preview_seq(clean_rna_sequence(seq)))
            for seq in population
            if not min_len <= len(clean_rna_sequence(seq)) <= max_len
        ]
        if invalid_lengths:
            raise ValueError(
                f"Population contains {len(invalid_lengths)} sequence(s) outside "
                f"{min_len} <= length <= {max_len}; examples={invalid_lengths[:5]}"
            )

        unique_population = ordered_unique(population)
        scored = []
        total = len(unique_population)
        pending = []
        for seq in unique_population:
            cached = self.scorer.cache.get(clean_rna_sequence(seq))
            if cached is not None:
                scored.append(cached)
            else:
                pending.append(seq)

        workers = max(1, int(getattr(self.args, "num_workers", 1)))
        if pending:
            if workers == 1:
                for seq in pending:
                    cand = self.scorer.evaluate(seq)
                    scored.append(cand)
            else:
                worker_devices = [
                    x.strip()
                    for x in str(getattr(self.args, "worker_visible_devices", "") or "").split(",")
                    if x.strip()
                ]
                with mp.get_context("spawn").Pool(
                    processes=workers,
                    initializer=_worker_init,
                    initargs=(self.args, worker_devices),
                ) as pool:
                    for cand in pool.imap_unordered(_worker_eval_sequence, pending):
                        self.scorer.cache[cand.sequence] = cand
                        scored.append(cand)

        scored_map = {cand.sequence: cand for cand in scored}
        ordered_scored = []
        for idx, seq in enumerate(unique_population, start=1):
            cand = scored_map[clean_rna_sequence(seq)]
            ordered_scored.append(cand)
            print(
                f"[Eval] generation={generation}/{self.args.generations} "
                f"candidate={idx}/{total} "
                f"len={len(cand.sequence)} "
                f"fitness={cand.fitness:.6f} "
                f"haddock={cand.details.get('approx_haddock_reward', 0.0):.4f} "
                f"gc={cand.details.get('gc_score', 0.0):.4f} "
                f"mfe={cand.details.get('mfe_score', 0.0):.4f} "
                f"iptm={cand.details.get('iptm', 0.0):.4f} "
                f"plddt={cand.details.get('complex_plddt', 0.0):.4f}"
            )
        ordered_scored.sort(key=lambda item: item.fitness, reverse=True)
        return ordered_scored

    def _update_global_best(self, ranked: Sequence[Candidate]):
        for cand in ranked:
            old = self.global_best.get(cand.sequence)
            if old is None or cand.fitness > old.fitness:
                self.global_best[cand.sequence] = cand

    def _apply_tail_stability_rerank(self, ranked: Sequence[Candidate], generation: int) -> List[Candidate]:
        repeat_eval = max(1, int(getattr(self.args, "stability_repeat_eval", 1)))
        if repeat_eval <= 1 or generation < self.stability_tail_start or not ranked:
            return list(ranked)

        configured_top_k = int(getattr(self.args, "stability_recheck_top_k", 0))
        auto_top_k = max(1, max(int(self.args.elite_size), int(self.args.top_k)))
        top_k = min(len(ranked), configured_top_k if configured_top_k > 0 else auto_top_k)
        if top_k <= 0:
            return list(ranked)

        # 最后 5% 代（默认）对头部候选做重复评测，再按“均值高、同分时波动小”排序，优先保留更稳定的子代。
        print(
            f"[GA-Stability] generation={generation}/{self.args.generations} "
            f"recheck_top_k={top_k} repeats={repeat_eval} "
            f"(tail starts at gen {self.stability_tail_start})",
            flush=True,
        )
        rechecked = []
        for rank_before, cand in enumerate(ranked[:top_k], start=1):
            stable_cand = self.scorer.evaluate_repeated(cand.sequence, repeats=repeat_eval)
            stable_cand.details["repeat_rank_before"] = float(rank_before)
            stable_cand.details["repeat_generation"] = float(generation)
            rechecked.append(stable_cand)
            print(
                f"[GA-Stability] rank_before={rank_before} "
                f"mean={stable_cand.fitness:.6f} "
                f"std={stable_cand.details.get('repeat_fitness_std', 0.0):.6f} "
                f"iptm={stable_cand.details.get('iptm', 0.0):.4f} "
                f"plddt={stable_cand.details.get('complex_plddt', 0.0):.4f}"
            )

        merged = rechecked + list(ranked[top_k:])
        merged.sort(
            key=lambda item: (item.fitness, -float(item.details.get("repeat_fitness_std", 0.0))),
            reverse=True,
        )
        return merged

    def breed_next_generation(self, ranked: Sequence[Candidate]) -> List[str]:
        elite_size = min(len(ranked), int(self.args.elite_size))
        next_population = [cand.sequence for cand in ranked[:elite_size]]
        seen = set(next_population)
        attempts = 0
        max_attempts = max(200, int(self.args.population_size) * 50)

        while len(next_population) < int(self.args.population_size) and attempts < max_attempts:
            attempts += 1
            parent_a = self.tournament_select([cand.sequence for cand in ranked])
            parent_b = self.tournament_select([cand.sequence for cand in ranked])
            child = self.crossover(parent_a, parent_b)
            child = self.mutate(child) if self.rng.random() < float(self.args.mutation_rate) else clean_rna_sequence(child)
            if not child:
                continue
            if child in seen and self.rng.random() < 0.8:
                child = self.mutate(child)
            if child in seen:
                continue
            seen.add(child)
            next_population.append(child)

        while len(next_population) < int(self.args.population_size):
            fallback = self.mutate(self.rng.choice([cand.sequence for cand in ranked]))
            if not fallback:
                fallback = self.random_sequence(int(self.args.min_len))
            next_population.append(self._enforce_length_bounds(fallback))
        return next_population

    def run(
        self,
        seeds: Sequence[str],
        output_dir: str,
        predictor: Boltz2ScorePredictor,
    ) -> Tuple[List[Candidate], List[Candidate]]:
        population = self.seed_population(seeds)
        history = []

        # ===== GENERATION-VISUALIZATION-BEGIN =====
        # 每代增量写出数据和图片；禁用时不改变原 GA 执行路径。
        generation_visualizer = None
        if not bool(getattr(self.args, "disable_generation_tracking", False)):
            generation_visualizer = GenerationVisualizer(output_dir, self.args)
            print(
                "[GenerationVisualization] enabled: "
                f"scope={generation_visualizer.scope}, cutoff={generation_visualizer.cutoff:g} A, "
                f"rna_chains={sorted(generation_visualizer.rna_chains)}, "
                f"protein_chains={sorted(generation_visualizer.protein_chains)}",
                flush=True,
            )
        # ===== GENERATION-VISUALIZATION-END =====

        for generation in range(int(self.args.generations)):
            current_generation = generation + 1
            ranked = self.evaluate_population(population, generation=current_generation)
            ranked = self._apply_tail_stability_rerank(ranked, generation=current_generation)
            self._update_global_best(ranked)
            best = ranked[0]
            history.append(best)
            print(
                f"[GA] generation={current_generation}/{self.args.generations} "
                f"best_fitness={best.fitness:.6f} "
                f"haddock={best.details.get('approx_haddock_reward', 0.0):.4f} "
                f"gc={best.details.get('gc_score', 0.0):.4f} "
                f"mfe={best.details.get('mfe_score', 0.0):.4f} "
                f"iptm={best.details.get('iptm', 0.0):.4f} "
                f"plddt={best.details.get('complex_plddt', 0.0):.4f} "
                f"len={len(best.sequence)}"
            )
            print("[GA] top3 this generation:")
            for rank, cand in enumerate(ranked[:3], start=1):
                print(
                    f"  #{rank} fitness={cand.fitness:.6f} "
                    f"haddock={cand.details.get('approx_haddock_reward', 0.0):.4f} "
                    f"gc={cand.details.get('gc_score', 0.0):.4f} "
                    f"mfe={cand.details.get('mfe_score', 0.0):.4f} "
                    f"iptm={cand.details.get('iptm', 0.0):.4f} "
                    f"plddt={cand.details.get('complex_plddt', 0.0):.4f} "
                    f"seq={cand.sequence}"
                )

            # ===== GENERATION-VISUALIZATION-BEGIN =====
            if generation_visualizer is not None:
                try:
                    generation_visualizer.record_generation(current_generation, ranked)
                except Exception as exc:
                    # 可视化属于旁路记录功能，任何失败都不应中断昂贵的 GA/Boltz 主任务。
                    print(
                        f"[GenerationVisualization] generation={current_generation} warning: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
            # ===== GENERATION-VISUALIZATION-END =====

            save_generation_checkpoint(
                output_dir=output_dir,
                generation=current_generation,
                ranked=ranked,
                history=history,
                predictor=predictor,
                top_k=int(self.args.top_k),
            )

            # # --- Early stopping: convergence detection ---
            if self.convergence_patience > 0:
                prev_best = self._convergence_best_fitness
                rel_improve = (best.fitness - prev_best) / max(1e-12, abs(prev_best))
                if rel_improve > self.convergence_tolerance:
                    self._convergence_no_improve_count = 0
                    self._convergence_best_fitness = best.fitness
                else:
                    self._convergence_no_improve_count += 1

                remaining = self.convergence_patience - self._convergence_no_improve_count
                print(
                    f"[GA-Convergence] gen={current_generation} "
                    f"best_fitness={best.fitness:.6f} "
                    f"rel_improve={rel_improve:.2e} "
                    f"no_improve={self._convergence_no_improve_count}/{self.convergence_patience}"
                    + (f" (early stop in {remaining} gens)" if remaining > 0 else " [CONVERGED]"),
                    flush=True,
                )

                if self._convergence_no_improve_count >= self.convergence_patience:
                    print(
                        f"[GA] Early stopping at generation {current_generation}/{self.args.generations} "
                        f"— no fitness improvement for {self.convergence_patience} consecutive generations. "
                        f"Best fitness={best.fitness:.6f}",
                        flush=True,
                    )
                    convergence_path = os.path.join(output_dir, "ga_convergence.json")
                    with open(convergence_path, "w", encoding="utf-8") as handle:
                        json.dump({
                            "convergence_generation": current_generation,
                            "total_generations_configured": int(self.args.generations),
                            "convergence_reason": f"no improvement for {self.convergence_patience} generations",
                            "convergence_patience": self.convergence_patience,
                            "convergence_tolerance": self.convergence_tolerance,
                            "best_fitness": best.fitness,
                            "best_sequence": best.sequence,
                        }, handle, ensure_ascii=False, indent=2)
                    print(f"[GA] Convergence info saved to {convergence_path}", flush=True)
                    break

            if current_generation < int(self.args.generations):
                population = self.breed_next_generation(ranked)

        all_ranked = sorted(self.global_best.values(), key=lambda item: item.fitness, reverse=True)
        return history, all_ranked


def build_predictor(args) -> Boltz2ScorePredictor:
    if str(args.score_crop_mode).startswith("sliding"):
        raise ValueError("Sliding window is disabled for GA mode. Use full|center|left|right.")

    return Boltz2ScorePredictor(
        template_yaml_path=args.boltz_template_yaml,
        target_len=args.score_target_len,
        crop_mode=args.score_crop_mode,
        window_stride=1,
        sequence_placeholder=args.boltz_sequence_placeholder,
        output_root=args.boltz_output_root,
        cache_dir=args.boltz_cache_dir,
        model=args.boltz_model,
        accelerator=args.boltz_accelerator,
        devices=max(1, int(args.boltz_devices)),
        allow_template_fallback=args.boltz_allow_template_fallback,
        checkpoint=args.boltz_checkpoint,
        score_field="iptm_plddt_score",
        rna_chain_ids=args.boltz_rna_chain_ids,
        protein_chain_ids=args.boltz_protein_chain_ids,
        output_format=args.boltz_output_format,
        iptm_weight=args.boltz_iptm_weight,
        plddt_weight=args.boltz_plddt_weight,
        enable_approx_haddock_rescore=(not args.disable_approx_haddock_rescore),
        approx_score_stage=args.approx_score_stage,
        approx_use_default_validated_aptamers=args.approx_use_default_validated_aptamers,
        approx_reference_target=args.approx_reference_target,
        approx_use_reference_as_air=args.approx_use_reference_as_air,
        reward_haddock_weight=args.reward_haddock_weight,
        reward_gc_weight=args.reward_gc_weight,
        reward_mfe_weight=args.reward_mfe_weight,
        reward_iptm_weight=args.reward_iptm_weight,
        reward_plddt_weight=args.reward_plddt_weight,
        no_kernels=args.boltz_no_kernels,
        verbose=args.boltz_verbose,
    )


# def load_seed_sequences(path: str, limit: int) -> List[str]:
def load_seed_sequences(path: str, limit: int, rng_seed: Optional[int] = None) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Seed sequence file not found: {path}")

    # seeds = []
    all_seqs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            seq = clean_rna_sequence(line.strip())
            if seq:
            #     seeds.append(seq)
            # if len(seeds) >= limit:
            #     break
    # if not seeds:
                all_seqs.append(seq)
    if not all_seqs:
        raise ValueError(f"No valid RNA sequences found in {path}")
    # return seeds
    # if limit <= 0 or limit >= len(all_seqs):
        # return all_seqs
    # if rng_seed is not None:
        # rng = random.Random(rng_seed)
    if limit <= 0 or limit >= len(all_seqs):
        return all_seqs
    if rng_seed is not None:
        rng = random.Random(rng_seed)
        return rng.sample(all_seqs, limit)
    return all_seqs[:limit]


def resolve_length_bounds(args, seeds: Sequence[str]) -> None:
    seed_lengths = [len(clean_rna_sequence(seq)) for seq in seeds if clean_rna_sequence(seq)]
    if not seed_lengths:
        raise ValueError("No valid seed lengths found for GA length bounds.")

    inferred_max_len = max(seed_lengths)
    if int(args.max_len) <= 0:
        args.max_len = inferred_max_len
        print(
            f"[GA] inferred --max_len={args.max_len} from initial seed population "
            f"(max seed length={inferred_max_len}).",
            flush=True,
        )
    else:
        args.max_len = int(args.max_len)

    args.min_len = int(args.min_len)
    if args.min_len < 1 or args.min_len > args.max_len:
        raise ValueError(
            f"Invalid length bounds: require 1 <= min_len <= max_len, got "
            f"min_len={args.min_len}, max_len={args.max_len}."
        )


def cleanup_generation_checkpoints(output_dir: str) -> None:
    pattern = os.path.join(output_dir, "ga_generation_*_top*.json")
    for path in glob.glob(pattern):
        try:
            os.remove(path)
        except OSError:
            pass


def save_results(output_dir: str, top_candidates: Sequence[Candidate], history: Sequence[Candidate], predictor: Boltz2ScorePredictor):
    os.makedirs(output_dir, exist_ok=True)
    cleanup_generation_checkpoints(output_dir)
    sequences_to_keep = [cand.sequence for cand in top_candidates]
    # ===== TOP10-CONTACT-HISTORY-RETENTION-BEGIN =====
    # 保留每一代 top10 对应的预测结构目录，供运行结束后计算 contact frequency / turnover。
    # 删除所有 TOP10-CONTACT-HISTORY-RETENTION 成对标记区块即可恢复原先仅保留最终 top 候选的行为。
    top10_history_path = os.path.join(output_dir, "ga_top10_history.json")
    if os.path.isfile(top10_history_path):
        try:
            with open(top10_history_path, "r", encoding="utf-8") as handle:
                retained_top10_records = json.load(handle)
            for record in retained_top10_records:
                sequence = str(record.get("sequence", "")).strip()
                if sequence and sequence not in sequences_to_keep:
                    sequences_to_keep.append(sequence)
        except Exception as exc:
            print(
                f"[Top10History] warning: failed to read {top10_history_path}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    # ===== TOP10-CONTACT-HISTORY-RETENTION-END =====
    predictor.prune_outputs_keep_sequences(sequences_to_keep)

    txt_path = os.path.join(output_dir, "ga_top10_sequences.txt")
    csv_path = os.path.join(output_dir, "ga_top10_metrics.csv")
    json_path = os.path.join(output_dir, "ga_top10.json")
    history_path = os.path.join(output_dir, "ga_generation_history.json")

    with open(txt_path, "w", encoding="utf-8") as handle:
        for idx, cand in enumerate(top_candidates, start=1):
            handle.write(f">{idx:02d}|fitness={cand.fitness:.6f}\n{cand.sequence}\n")

    csv_fields = [
        "rank",
        "sequence",
        "fitness",
        "iptm",
        "complex_plddt",
        "approx_haddock_reward",
        "approx_haddock_score",
        "haddock_status",
        "gc_score",
        "gc_ratio",
        "mfe",
        "mfe_score",
        "length",
        "pred_score",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for idx, cand in enumerate(top_candidates, start=1):
            row = {"rank": idx, "sequence": cand.sequence}
            row.update({key: cand.details.get(key) for key in csv_fields if key not in {"rank", "sequence"}})
            writer.writerow(row)

    json_payload = []
    for idx, cand in enumerate(top_candidates, start=1):
        predictor.mark_best_sequence(cand.sequence, sample_index=idx, reward=cand.fitness, pred_score=cand.details.get("pred_score"))
        json_payload.append(
            {
                "rank": idx,
                "sequence": cand.sequence,
                "fitness": cand.fitness,
                "details": cand.details,
                "run_dir": str(predictor.get_sequence_run_dir(cand.sequence) or ""),
            }
        )
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(json_payload, handle, ensure_ascii=False, indent=2)

    history_payload = [
        {
            "generation": idx + 1,
            "sequence": cand.sequence,
            "fitness": cand.fitness,
            "details": cand.details,
        }
        for idx, cand in enumerate(history)
    ]
    with open(history_path, "w", encoding="utf-8") as handle:
        json.dump(history_payload, handle, ensure_ascii=False, indent=2)


def save_generation_checkpoint(
    output_dir: str,
    generation: int,
    ranked: Sequence[Candidate],
    history: Sequence[Candidate],
    predictor: Boltz2ScorePredictor,
    top_k: int,
):
    os.makedirs(output_dir, exist_ok=True)
    top_candidates = list(ranked[:top_k])
    latest_json = os.path.join(output_dir, "ga_latest_top.json")
    progress_log = os.path.join(output_dir, "ga_progress.log")

    payload = []
    for rank, cand in enumerate(top_candidates, start=1):
        payload.append(
            {
                "generation": generation,
                "rank": rank,
                "sequence": cand.sequence,
                "fitness": cand.fitness,
                "details": cand.details,
                "run_dir": str(predictor.get_sequence_run_dir(cand.sequence) or ""),
            }
        )

    with open(latest_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    # ===== TOP10-CONTACT-HISTORY-RETENTION-BEGIN =====
    # 累计保存“每代 top10”，而不是像 ga_latest_top.json 那样被下一代覆盖。
    # JSON 保留完整 details；CSV 提供结构路径与存在性，便于后处理 contact map。
    retained_top10 = list(ranked[: min(10, len(ranked))])
    history_json = os.path.join(output_dir, "ga_top10_history.json")
    history_csv = os.path.join(output_dir, "ga_top10_history.csv")
    history_records = []
    if generation != 1 and os.path.isfile(history_json):
        try:
            with open(history_json, "r", encoding="utf-8") as handle:
                loaded_records = json.load(handle)
            if isinstance(loaded_records, list):
                history_records = [
                    record
                    for record in loaded_records
                    if int(record.get("generation", -1)) != int(generation)
                ]
        except Exception as exc:
            print(
                f"[Top10History] generation={generation} warning: "
                f"{type(exc).__name__}: {exc}; rebuilding history from this generation",
                flush=True,
            )
            history_records = []

    for rank, cand in enumerate(retained_top10, start=1):
        structure_path = str(cand.details.get("predicted_structure_path", "") or "")
        history_records.append(
            {
                "generation": int(generation),
                "rank": int(rank),
                "sequence": cand.sequence,
                "fitness": float(cand.fitness),
                "predicted_structure_path": structure_path,
                "structure_exists_at_checkpoint": bool(structure_path and os.path.isfile(structure_path)),
                "details": cand.details,
                "run_dir": str(predictor.get_sequence_run_dir(cand.sequence) or ""),
            }
        )
    history_records.sort(key=lambda row: (int(row.get("generation", 0)), int(row.get("rank", 0))))

    history_tmp = f"{history_json}.tmp"
    with open(history_tmp, "w", encoding="utf-8") as handle:
        json.dump(history_records, handle, ensure_ascii=False, indent=2)
    os.replace(history_tmp, history_json)

    with open(history_csv, "w", encoding="utf-8", newline="") as handle:
        fields = [
            "generation", "rank", "sequence", "fitness",
            "predicted_structure_path", "structure_exists_at_checkpoint", "run_dir",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in history_records:
            writer.writerow({field: record.get(field, "") for field in fields})

    print(
        f"[Top10History] generation={generation}: retained {len(retained_top10)} candidates; "
        f"cumulative_records={len(history_records)}",
        flush=True,
    )
    # ===== TOP10-CONTACT-HISTORY-RETENTION-END =====

    best = ranked[0]
    history_best = max(history, key=lambda cand: cand.fitness)
    with open(progress_log, "a", encoding="utf-8") as handle:
        handle.write(
            f"generation={generation} "
            f"current_best={best.fitness:.6f} "
            f"history_best={history_best.fitness:.6f} "
            f"iptm={best.details.get('iptm', 0.0):.4f} "
            f"plddt={best.details.get('complex_plddt', 0.0):.4f} "
            f"seq={best.sequence}\n"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genetic algorithm optimization for RNA aptamers generated by generate.py."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=r"D:\RNA_code\boltz2\Trio-main\cycle678_ft\generation\small_complete_answer",
        help="Default seed file from generate.py: small_complete_answer",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed_count", type=int, default=100, help="How many generated sequences to use as GA seeds")
    # parser.add_argument("--seed_count", type=int, default=100, help="Deprecated compatibility option; the initial population is sampled from the full input pool")

    parser.add_argument("--population_size", type=int, default=50)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--elite_size", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--tournament_size", type=int, default=4)
    parser.add_argument("--crossover_rate", type=float, default=0.9)
    parser.add_argument("--mutation_rate", type=float, default=0.9)
    parser.add_argument("--substitution_rate", type=float, default=0.08)
    parser.add_argument("--indel_rate", type=float, default=0.15)
    parser.add_argument("--min_len", type=int, default=20)
    parser.add_argument("--max_len", type=int, default=59, help="0 means infer from the max length in the initial seed population")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stability_tail_ratio",
        type=float,
        default=0.05,
        help="Apply repeated re-evaluation in the last N%% generations (default 5%%).",
    )
    parser.add_argument(
        "--stability_repeat_eval",
        type=int,
        default=3,
        help="Repeated Boltz evaluations per candidate in tail generations. <=1 disables this feature.",
    )
    parser.add_argument(
        "--stability_recheck_top_k",
        type=int,
        default=5,
        help="How many top candidates to re-evaluate in tail generations. 0 means auto=max(elite_size, top_k).",
    )

    parser.add_argument(
        "--weight_iptm",
        type=float,
        default=None,
        help="Deprecated compatibility arg. GA ranking uses MCTS-style reward; keep in sync with predictor/reward settings.",
    )
    parser.add_argument(
        "--weight_plddt",
        type=float,
        default=None,
        help="Deprecated compatibility arg. GA ranking uses MCTS-style reward; keep in sync with predictor/reward settings.",
    )

    parser.add_argument("--score_target_len", type=int, default=200)
    parser.add_argument(
        "--score_crop_mode",
        type=str,
        default="full",
        choices=["full", "center", "left", "right"],
    )

    # parser.add_argument("--boltz_project_dir", type=str, default="/data5/zsf/RNA_code/boltz2/boltz-main")
    parser.add_argument("--boltz_executable", type=str, default="/home/zsf/anaconda3/envs/aptamers/bin/python -m boltz.main")
    parser.add_argument("--boltz_template_yaml", type=str, required=True)
    parser.add_argument("--boltz_sequence_placeholder", type=str, default="__RNA_SEQ__")
    parser.add_argument("--boltz_output_root", type=str, default="./ga_output/RBD_output/core_aptamers/ga_boltz2_hdock_runs")
    parser.add_argument("--boltz_cache_dir", type=str, default="./cache")
    parser.add_argument("--boltz_model", type=str, default="boltz2", choices=["boltz1", "boltz2"])
    parser.add_argument("--boltz_accelerator", type=str, default="gpu", choices=["gpu", "cpu", "tpu"])
    parser.add_argument("--boltz_devices", type=int, default=1)
    parser.add_argument("--boltz_allow_multi_device", action="store_true")
    parser.add_argument("--device", default="3")
    parser.add_argument("--boltz_visible_devices", type=str, default="3", help="Set CUDA_VISIBLE_DEVICES for Boltz subprocess, e.g. '0' or '0,1'")
    parser.add_argument("--boltz_oom_fallback_to_cpu", action="store_true", help="Retry a failed GPU Boltz score on CPU when CUDA OOM happens")
    parser.add_argument("--boltz_allow_template_fallback", action="store_true", help="Retry once without YAML templates when Boltz template parsing fails")
    parser.add_argument("--boltz_checkpoint", type=str, default="")
    parser.add_argument("--boltz_rna_chain_ids", type=str, default="R")
    parser.add_argument("--boltz_protein_chain_ids", type=str, default="A")
    parser.add_argument("--boltz_output_format", type=str, default="mmcif", choices=["pdb", "mmcif"])
    parser.add_argument("--disable_approx_haddock_rescore", action="store_true")
    parser.add_argument("--approx_score_stage", type=str, default="all", choices=["it0", "it1", "water", "all"])
    parser.add_argument("--approx_use_default_validated_aptamers", action="store_true")
    parser.add_argument("--approx_reference_target", type=str, default="rbd", choices=["cd3", "rbd", "myc", "myc_max"], help="Built-in reference target used when --approx_use_default_validated_aptamers is enabled.")
    parser.add_argument("--approx_use_reference_as_air", action="store_true")
    
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=[
            "full",
            "no_interface",
            "no_confidence",
            "no_reg",
            "only_haddock",
            "only_confidence",
            "only_reg",
        ],
        help="Ablation switch for the 5-term fitness composition. "
        "full (default) = interface+gc+mfe+iptm+plddt weighted mean; "
        "no_interface = drop approx-HADDOCK (interface) term; "
        "no_confidence = drop iptm+plddt (Boltz confidence); "
        "no_reg = drop gc+mfe (sequence/folding regularization); "
        "only_haddock / only_confidence / only_reg = use only that single component/group. "
        "For non-full modes, kept weights are additively boosted so their sum returns to 1 (equal increment per term).",
    )
    
    parser.add_argument("--reward_haddock_weight", type=float, default=0.6)
    parser.add_argument("--reward_gc_weight", type=float, default=0.15)
    parser.add_argument("--reward_mfe_weight", type=float, default=0.15)
    parser.add_argument("--reward_iptm_weight", type=float, default=0.05)
    parser.add_argument("--reward_plddt_weight", type=float, default=0.05)
    parser.add_argument("--boltz_iptm_weight", type=float, default=0.2)
    parser.add_argument("--boltz_plddt_weight", type=float, default=0.8)
    parser.add_argument("--boltz_no_kernels", action="store_true")
    parser.add_argument("--boltz_verbose", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4, help="Parallel scoring workers for GA evaluation.")
    parser.add_argument(
        "--worker_visible_devices",
        type=str,
        default="0,1,2,3",
        help="Comma-separated CUDA_VISIBLE_DEVICES assignments per worker, e.g. '0,1,2,3'.",
    )
    parser.add_argument(
        "--convergence_patience",
        type=int,
        default=5,
        help="Stop early if best fitness does not improve for N consecutive generations (default 5). Set to 0 to disable early stopping.",
    )
    parser.add_argument(
        "--convergence_tolerance",
        type=float,
        default=1e-4,
        help="Minimum relative improvement in best fitness to reset the patience counter (default 1e-4).",
    )

    # ===== GENERATION-VISUALIZATION-BEGIN =====
    parser.add_argument(
        "--tracking_scope",
        choices=["best", "all"],
        default="best",
        help=(
            "Per-generation visualization scope: 'best' records the generation-best individual; "
            "'all' records all ranked individuals and contact proportions (default: best)."
        ),
    )
    parser.add_argument(
        "--contact_cutoff",
        type=float,
        default=4.0,
        help="RNA/protein heavy-atom distance cutoff in angstrom for a protein contact (default: 4.0).",
    )
    parser.add_argument(
        "--disable_generation_tracking",
        action="store_true",
        help="Disable per-generation fitness/contact data and plots.",
    )
    # ===== GENERATION-VISUALIZATION-END =====

    return parser


def main():
    args = build_parser().parse_args()
    if args.weight_iptm is not None and abs(float(args.weight_iptm) - float(args.boltz_iptm_weight)) > 1e-12:
        print(
            f"[GA] note: --weight_iptm={args.weight_iptm} is ignored for ranking; "
            f"using MCTS-style reward weights with predictor base weight --boltz_iptm_weight={args.boltz_iptm_weight}.",
            flush=True,
        )
    if args.weight_plddt is not None and abs(float(args.weight_plddt) - float(args.boltz_plddt_weight)) > 1e-12:
        print(
            f"[GA] note: --weight_plddt={args.weight_plddt} is ignored for ranking; "
            f"using MCTS-style reward weights with predictor base weight --boltz_plddt_weight={args.boltz_plddt_weight}.",
            flush=True,
        )
    args.weight_iptm = float(args.boltz_iptm_weight)
    args.weight_plddt = float(args.boltz_plddt_weight)
    args.stability_tail_ratio = max(0.0, min(1.0, float(args.stability_tail_ratio)))
    args.stability_repeat_eval = max(1, int(args.stability_repeat_eval))
    args.stability_recheck_top_k = max(0, int(args.stability_recheck_top_k))
    args.num_workers = max(1, int(args.num_workers))
    start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    # Load the full pool so length-eligible seeds are not hidden after the first N rows.
    # seed_count is applied inside seed_population after filtering by min_len/max_len.
    seeds = load_seed_sequences(args.input_file, limit=0)
    resolve_length_bounds(args, seeds)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(getattr(args,"boltz_visible_devices", "") or "0")
    predictor = build_predictor(args)
    print(
        "[GA] predictor config: "
        f"cache_dir={predictor.cache_dir} "
        f"accelerator={predictor.accelerator} "
        f"devices={predictor.devices} "
        f"weights=(iptm={predictor.iptm_weight:.2f},plddt={predictor.plddt_weight:.2f}) "
        f"reward=(had={predictor.reward_haddock_weight:.2f},gc={predictor.reward_gc_weight:.2f},"
        f"mfe={predictor.reward_mfe_weight:.2f},iptm={predictor.reward_iptm_weight:.2f},"
        f"plddt={predictor.reward_plddt_weight:.2f}) "
        f"approx_haddock=(enabled={predictor.enable_approx_haddock_rescore},stage={predictor.approx_score_stage},"
        f"reference_target={predictor.approx_reference_target},"
        f"air_proxy={predictor.approx_use_reference_as_air}) "
        f"stability=(tail_ratio={args.stability_tail_ratio:.2f},repeats={args.stability_repeat_eval},"
        f"recheck_top_k={args.stability_recheck_top_k or 'auto'})",
        flush=True,
    )
    print(f"[GA] ablation_mode={args.ablation}", flush=True)
    scorer = SequenceScorer(predictor, args)
    optimizer = GeneticOptimizer(scorer, args)
    history, ranked = optimizer.run(
        seeds,
        output_dir=args.output_dir,
        predictor=predictor,
    )
    top_candidates = ranked[: int(args.top_k)]
    save_results(args.output_dir, top_candidates, history, predictor)
    # print(f"[GA] finished in {(time.time() - start) / 60.0:.2f} min")

    elapsed_min = (time.time() - start) / 60.0
    convergence_path = os.path.join(args.output_dir, "ga_convergence.json")
    if os.path.exists(convergence_path):
        with open(convergence_path, "r", encoding="utf-8") as handle:
            conv = json.load(handle)
        print(
            f"[GA] Converged at generation {conv['convergence_generation']}/"
            f"{conv['total_generations_configured']} "
            f"({conv['convergence_generation']}/{conv['total_generations_configured']} rounds) "
            f"with best fitness={conv['best_fitness']:.6f}"
        )
    else:
        print(f"[GA] No early stopping triggered (ran all {args.generations} generations)")
    print(f"[GA] finished in {elapsed_min:.2f} min")
    print(f"[GA] saved top {len(top_candidates)} candidates to {args.output_dir}")


if __name__ == "__main__":
    main()
