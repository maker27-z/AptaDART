from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import yaml

from utils.docking.approx_haddock_predictor import ApproxHADDOCKScorePredictor


class Boltz2ScorePredictor(object):
    """
    Predictor that uses the Boltz Python API directly (no subprocess).
    Model is loaded once and stays on GPU for repeated predictions.

    Expected template YAML:
      - include a placeholder token (default: __RNA_SEQ__) where the generated
        RNA sequence should be injected.
    """

    def __init__(
        self,
        template_yaml_path: str,
        target_len: int = 200,
        crop_mode: str = "center",
        window_stride: int = 1,
        sequence_placeholder: str = "__RNA_SEQ__",
        output_root: str = "./output/boltz2_runs",
        cache_dir: Optional[str] = None,
        model: str = "boltz2",
        accelerator: str = "gpu",
        devices: int = 1,
        allow_template_fallback: bool = False,
        checkpoint: Optional[str] = None,
        score_field: str = "iptm_plddt_score",
        rna_chain_ids: str = "",
        protein_chain_ids: str = "",
        output_format: str = "mmcif",
        iptm_weight: float = 0.2,
        plddt_weight: float = 0.8,
        enable_approx_haddock_rescore: bool = False,
        approx_score_stage: str = "it1",
        approx_reference_bonus_weight: float = 0.0,
        approx_use_default_validated_aptamers: bool = False,
        approx_reference_target: str = "cd3",
        approx_use_reference_as_air: bool = False,
        approx_eair_base_penalty: float = 50.0,
        reward_haddock_weight: float = 0.60,
        reward_gc_weight: float = 0.15,
        reward_mfe_weight: float = 0.15,
        reward_iptm_weight: float = 0.05,
        reward_plddt_weight: float = 0.05,
        no_kernels: bool = False,
        verbose: bool = False,
    ):
        self.template_yaml_path = self._resolve_path(template_yaml_path, Path.cwd())
        if not self.template_yaml_path.exists():
            raise FileNotFoundError(f"Boltz template YAML not found: {self.template_yaml_path}")

        self.target_len = int(target_len)
        self.crop_mode = crop_mode
        self.window_stride = max(1, int(window_stride))
        self.sequence_placeholder = sequence_placeholder
        self.output_root = self._resolve_path(output_root, Path.cwd())
        self.output_root.mkdir(parents=True, exist_ok=True)

        if cache_dir:
            self.cache_dir = Path(cache_dir).expanduser().resolve()
        else:
            from boltz.main import get_cache_path
            self.cache_dir = Path(get_cache_path()).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.accelerator = accelerator
        self.devices = max(1, int(devices))
        self.allow_template_fallback = bool(allow_template_fallback)
        self.checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else None
        if self.checkpoint is not None and not self.checkpoint.exists():
            raise FileNotFoundError(f"Boltz checkpoint not found: {self.checkpoint}")
        self.score_field = score_field
        if self.score_field not in {"iptm_plddt_score", "iptm", "complex_plddt"}:
            raise ValueError(
                f"Unsupported score_field={self.score_field}. "
                "Use one of: iptm_plddt_score, iptm, complex_plddt."
            )
        self.output_format = str(output_format or "mmcif").strip().lower()
        if self.output_format not in {"pdb", "mmcif"}:
            raise ValueError(f"Unsupported output_format={self.output_format}. Use `pdb` or `mmcif`.")
        self.iptm_weight = float(iptm_weight)
        self.plddt_weight = float(plddt_weight)
        self.enable_approx_haddock_rescore = bool(enable_approx_haddock_rescore)
        self.approx_score_stage = str(approx_score_stage).strip().lower()
        self.approx_reference_bonus_weight = float(approx_reference_bonus_weight)
        self.approx_use_default_validated_aptamers = bool(approx_use_default_validated_aptamers)
        self.approx_reference_target = str(
            approx_reference_target or ApproxHADDOCKScorePredictor.DEFAULT_REFERENCE_TARGET
        ).strip()
        self.approx_use_reference_as_air = bool(approx_use_reference_as_air)
        self.approx_eair_base_penalty = float(approx_eair_base_penalty)
        self.reward_haddock_weight = float(reward_haddock_weight)
        self.reward_gc_weight = float(reward_gc_weight)
        self.reward_mfe_weight = float(reward_mfe_weight)
        self.reward_iptm_weight = float(reward_iptm_weight)
        self.reward_plddt_weight = float(reward_plddt_weight)
        self.no_kernels = bool(no_kernels)
        self.verbose = bool(verbose)
        self._caller_cwd = Path.cwd().resolve()
        self.score_name = f"Boltz2:confidence.{self.score_field}"

        self._template_text = self.template_yaml_path.read_text(encoding="utf-8")
        if self.sequence_placeholder not in self._template_text:
            raise ValueError(
                f"Placeholder `{self.sequence_placeholder}` not found in template: {self.template_yaml_path}"
            )
        self._template_schema = yaml.safe_load(self._template_text)
        self._chain_order, self._chain_type_map = self._extract_chain_metadata(self._template_schema)
        self._chain_index_map = {cid: i for i, cid in enumerate(self._chain_order)}
        self.rna_chain_ids = self._resolve_chain_ids(rna_chain_ids, "rna")
        self.protein_chain_ids = self._resolve_chain_ids(protein_chain_ids, "protein")
        self.approx_haddock_scorer = None
        if self.enable_approx_haddock_rescore:
            self.approx_haddock_scorer = ApproxHADDOCKScorePredictor(
                protein_chain_ids=self.protein_chain_ids,
                rna_chain_ids=self.rna_chain_ids,
                score_stage=self.approx_score_stage,
                reference_bonus_weight=self.approx_reference_bonus_weight,
                use_default_validated_aptamers=self.approx_use_default_validated_aptamers,
                reference_target=self.approx_reference_target,
                use_reference_as_air=self.approx_use_reference_as_air,
                eair_base_penalty=self.approx_eair_base_penalty,
                verbose=self.verbose,
            )
        self._derived_score_fields = {"iptm_plddt_score"}
        self._model = None
        self._trainer = None
        if self.verbose:
            print(
                f"[Boltz2ScorePredictor] cfg: accelerator={self.accelerator}, "
                f"devices={self.devices}, cache={self.cache_dir}, "
                f"output_format={self.output_format}"
            )
            print(
                f"[Boltz2ScorePredictor] score weights: "
                f"iptm_weight={self.iptm_weight:.2f}, plddt_weight={self.plddt_weight:.2f}, "
                f"score_field={self.score_field}"
            )
            print(
                f"[Boltz2ScorePredictor] fallbacks: "
                f"template={self.allow_template_fallback}"
            )
            print(
                f"[Boltz2ScorePredictor] chains: proteins={self.protein_chain_ids or 'auto-none'}, "
                f"rna={self.rna_chain_ids or 'auto-none'}"
            )
            print(
                f"[Boltz2ScorePredictor] reward weights: "
                f"haddock={self.reward_haddock_weight:.2f}, gc={self.reward_gc_weight:.2f}, "
                f"mfe={self.reward_mfe_weight:.2f}, iptm={self.reward_iptm_weight:.2f}, "
                f"plddt={self.reward_plddt_weight:.2f}"
            )
            print(
                f"[Boltz2ScorePredictor] approx_haddock: enabled={self.enable_approx_haddock_rescore}, "
                f"stage={self.approx_score_stage}, refs={self.approx_use_default_validated_aptamers}, "
                f"reference_target={self.approx_reference_target}, "
                f"air_proxy={self.approx_use_reference_as_air}"
            )
        # Sequence-level cache to avoid repeated expensive boltz calls.
        self._raw_score_cache = {}
        self._raw_metrics_cache = {}
        self._error_cache = {}
        self._sequence_run_info = {}
        self._active_sample_baseline = None
        self._active_sample_index = None

    @staticmethod
    def _resolve_path(path: Union[str, Path], base_dir: Path) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        return p

    @staticmethod
    def _clean_sequence(sequence) -> str:
        if sequence is None:
            return ""
        seq = str(sequence).upper().replace("T", "U")
        return "".join(ch for ch in seq if ch in {"A", "C", "G", "U", "N"})

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return

        import warnings
        warnings.filterwarnings("ignore", message=".*tensorboardX.*")
        warnings.filterwarnings("ignore", message=".*loaded checkpoint.*")
        warnings.filterwarnings("ignore", message=".*does not have many workers.*")
        

        import torch
        torch.set_float32_matmul_precision('medium')
        from pytorch_lightning import Trainer
        from boltz.main import (
            MSAModuleArgs,
            BoltzDiffusionParams,
            Boltz2DiffusionParams,
            BoltzSteeringParams,
            PairformerArgs,
            PairformerArgsV2,
            download_boltz1,
            download_boltz2,
        )
        from boltz.model.models.boltz1 import Boltz1
        from boltz.model.models.boltz2 import Boltz2

        if self.model == "boltz1":
            download_boltz1(self.cache_dir)
        else:
            download_boltz2(self.cache_dir)

        if self.model == "boltz2":
            diffusion_params = Boltz2DiffusionParams()
            pairformer_args = PairformerArgsV2()
        else:
            diffusion_params = BoltzDiffusionParams()
            pairformer_args = PairformerArgs()

        msa_args = MSAModuleArgs()

        ckpt = self.checkpoint
        if ckpt is None:
            ckpt = self.cache_dir / ("boltz2_conf.ckpt" if self.model == "boltz2" else "boltz1_conf.ckpt")

        predict_args = {
            "recycling_steps": 3,
            "sampling_steps": 200,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": True,
            "write_full_pae": False,
            "write_full_pde": False,
        }

        steering_args = BoltzSteeringParams()
        model_cls = Boltz2 if self.model == "boltz2" else Boltz1
        self._model = model_cls.load_from_checkpoint(
            ckpt,
            strict=True,
            predict_args=predict_args,
            map_location="cpu",
            diffusion_process_args=asdict(diffusion_params),
            ema=False,
            use_kernels=not self.no_kernels,
            pairformer_args=asdict(pairformer_args),
            msa_args=asdict(msa_args),
            steering_args=asdict(steering_args),
        )
        self._model.eval()

        precision = "bf16-mixed" if self.model == "boltz2" else 32
        self._trainer = Trainer(
            default_root_dir=str(self.output_root),
            accelerator=self.accelerator,
            devices=self.devices,
            precision=precision,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        if self.verbose:
            print(f"[Boltz2ScorePredictor] model loaded: {ckpt} on {self.accelerator}:{self.devices}")

    def _get_windows(self, sequence: str, target_len: int, crop_mode: str):
        seq = self._clean_sequence(sequence)
        if not seq:
            return [""], [0], ""

        if crop_mode == "full" or target_len <= 0:
            return [seq], [0], seq

        if len(seq) <= target_len:
            return [seq], [0], seq

        if crop_mode == "left":
            start = 0
            return [seq[start:start + target_len]], [start], seq
        if crop_mode == "right":
            start = len(seq) - target_len
            return [seq[start:start + target_len]], [start], seq
        if crop_mode == "center":
            start = (len(seq) - target_len) // 2
            return [seq[start:start + target_len]], [start], seq
        if crop_mode in {"sliding_max", "sliding_mean", "sliding_hybrid"}:
            starts = list(range(0, len(seq) - target_len + 1, self.window_stride))
            if starts[-1] != len(seq) - target_len:
                starts.append(len(seq) - target_len)
            windows = [seq[s:s + target_len] for s in starts]
            return windows, starts, seq

        raise ValueError(
            f"Unknown crop_mode={crop_mode}. "
            f"Use one of: full, center, left, right, sliding_max, sliding_mean, sliding_hybrid."
        )

    @staticmethod
    def _remove_output_path(path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.exists() and path.is_dir():
                shutil.rmtree(path)
        except Exception:
            pass

    def _drop_sequence_output(self, sequence: str) -> None:
        clean = self._clean_sequence(sequence)
        if not clean:
            return
        info = self._sequence_run_info.pop(clean, None)
        # [ROLLBACK MARKER] Previous mistaken change only removed the tracked run_dir
        # and kept caches alive, which could leave score cache pointing to a deleted structure.
        # if not isinstance(info, dict):
        #     return
        # run_dir_str = info.get("run_dir")
        # if run_dir_str:
        #     self._remove_output_path(Path(run_dir_str))
        run_dirs = set()
        if isinstance(info, dict):
            run_dir_str = info.get("run_dir")
            if run_dir_str:
                run_dirs.add(str(Path(run_dir_str).resolve()))
        seq_hash = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16]
        run_dirs.add(str((self.output_root / f"seq_{seq_hash}").resolve()))
        run_dirs.add(str((self.output_root / f"seq_{seq_hash}_notpl").resolve()))
        for run_dir_str in run_dirs:
            self._remove_output_path(Path(run_dir_str))
        self._raw_score_cache.pop(clean, None)
        self._raw_metrics_cache.pop(clean, None)
        self._error_cache.pop(clean, None)

    def _prune_sequence_extra_outputs(self, sequence: str) -> None:
        clean = self._clean_sequence(sequence)
        if not clean:
            return
        info = self._sequence_run_info.get(clean)
        if not isinstance(info, dict):
            return
        keep_run_dir = info.get("run_dir")
        keep_path = Path(keep_run_dir).resolve() if keep_run_dir else None
        seq_hash = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16]
        for candidate in (
            (self.output_root / f"seq_{seq_hash}").resolve(),
            (self.output_root / f"seq_{seq_hash}_notpl").resolve(),
        ):
            if keep_path is not None and candidate == keep_path:
                continue
            self._remove_output_path(candidate)

    def begin_sample_output_tracking(self, sample_index: Optional[int] = None) -> None:
        self._active_sample_baseline = set(self._sequence_run_info.keys())
        self._active_sample_index = sample_index

    def prune_sample_outputs_keep_best(self, keep_sequence: Optional[str], sample_index: Optional[int] = None) -> None:
        keep_clean = self._clean_sequence(keep_sequence)
        baseline = set(self._active_sample_baseline or set())
        tracked_sequences = list(self._sequence_run_info.keys())
        for sequence in tracked_sequences:
            if sequence in baseline:
                continue
            if keep_clean and sequence == keep_clean:
                continue
            self._drop_sequence_output(sequence)
        if keep_clean:
            self._prune_sequence_extra_outputs(keep_clean)
        self._active_sample_baseline = None
        self._active_sample_index = sample_index

    def prune_outputs_keep_sequences(self, keep_sequences: List[str]) -> None:
        keep_clean = {self._clean_sequence(seq) for seq in keep_sequences if self._clean_sequence(seq)}
        keep_run_dirs = set()

        for sequence in list(self._sequence_run_info.keys()):
            if sequence in keep_clean:
                run_dir = self.get_sequence_run_dir(sequence)
                if run_dir is not None:
                    keep_run_dirs.add(str(run_dir.resolve()))
                self._prune_sequence_extra_outputs(sequence)
                continue
            self._drop_sequence_output(sequence)

        if self.output_root.exists():
            for child in self.output_root.iterdir():
                child_name = child.name
                child_resolved = str(child.resolve()) if child.exists() else str(child)
                if child_name.startswith("BEST_sample"):
                    self._remove_output_path(child)
                    continue
                if child_name.startswith("seq_") and child_resolved not in keep_run_dirs:
                    self._remove_output_path(child)

    def _build_input_yaml(self, sequence: str, drop_templates: bool = False) -> Tuple[Path, str]:
        seq_hash = hashlib.sha1(sequence.encode("utf-8")).hexdigest()[:16]
        run_key = f"seq_{seq_hash}" if not drop_templates else f"seq_{seq_hash}_notpl"
        run_dir = self.output_root / run_key
        run_dir.mkdir(parents=True, exist_ok=True)
        input_yaml = run_dir / f"{run_key}.yaml"
        yaml_text = self._render_yaml_text(sequence, drop_templates=drop_templates)
        input_yaml.write_text(yaml_text, encoding="utf-8")
        return input_yaml, run_key

    @staticmethod
    def _replace_placeholder(obj, placeholder: str, sequence: str):
        if isinstance(obj, str):
            return obj.replace(placeholder, sequence)
        if isinstance(obj, list):
            return [Boltz2ScorePredictor._replace_placeholder(x, placeholder, sequence) for x in obj]
        if isinstance(obj, dict):
            return {k: Boltz2ScorePredictor._replace_placeholder(v, placeholder, sequence) for k, v in obj.items()}
        return obj

    @staticmethod
    def _as_list(value):
        if isinstance(value, list):
            return value
        if value is None:
            return []
        return [value]

    @staticmethod
    def _split_csv_ids(text: str) -> List[str]:
        if not text:
            return []
        return [x.strip() for x in str(text).split(",") if x.strip()]

    @staticmethod
    def _to_float_or_none(value):
        try:
            if value is None:
                return None
            return float(value)
        except Exception:
            return None

    def _extract_chain_metadata(self, schema: dict) -> Tuple[List[str], Dict[str, str]]:
        order = []
        type_map = {}
        if not isinstance(schema, dict):
            return order, type_map
        seqs = schema.get("sequences", [])
        if not isinstance(seqs, list):
            return order, type_map
        for item in seqs:
            if not isinstance(item, dict):
                continue
            for entity_type, payload in item.items():
                if not isinstance(payload, dict):
                    continue
                ids = self._as_list(payload.get("id"))
                for cid in ids:
                    cid_str = str(cid)
                    order.append(cid_str)
                    type_map[cid_str] = str(entity_type)
        return order, type_map

    def _resolve_chain_ids(self, user_ids_csv: str, entity_type: str) -> List[str]:
        user_ids = self._split_csv_ids(user_ids_csv)
        if user_ids:
            return [cid for cid in user_ids if cid in self._chain_index_map]
        return [cid for cid, tp in self._chain_type_map.items() if tp == entity_type]

    def _confidence_metrics(self, payload: dict) -> dict:
        metrics = {}
        if not isinstance(payload, dict):
            return metrics

        for key in [
            "confidence_score",
            "ptm",
            "iptm",
            "complex_plddt",
            "complex_iplddt",
            "complex_pde",
            "complex_ipde",
        ]:
            if key in payload:
                v = self._to_float_or_none(payload.get(key))
                if v is not None:
                    metrics[key] = v
        iptm = self._to_float_or_none(payload.get("iptm"))
        if iptm is None:
            iptm = self._to_float_or_none(payload.get("ptm"))
        complex_plddt = self._to_float_or_none(payload.get("complex_plddt"))
        if iptm is None or complex_plddt is None:
            return metrics
        weight_sum = self.iptm_weight + self.plddt_weight
        if weight_sum > 0:
            metrics["iptm_plddt_score"] = (
                self.iptm_weight * iptm
                + self.plddt_weight * complex_plddt
            ) / weight_sum
        else:
            metrics["iptm_plddt_score"] = 0.5 * iptm + 0.5 * complex_plddt
        return metrics

    @staticmethod
    def _to_abs_if_needed(path_str: str, base_dir: Path, fallback_dir: Optional[Path] = None) -> str:
        p = Path(path_str).expanduser()
        if not p.is_absolute():
            p1 = (base_dir / p).resolve()
            if p1.exists():
                return str(p1)
            if fallback_dir is not None:
                p2 = (fallback_dir / p).resolve()
                if p2.exists():
                    return str(p2)
            # Keep deterministic even if currently missing.
            p = p1
        return str(p)

    def _normalize_template_paths(self, schema: dict):
        base_dir = self.template_yaml_path.parent
        fallback_dir = self._caller_cwd

        templates = schema.get("templates", [])
        if isinstance(templates, list):
            for t in templates:
                if not isinstance(t, dict):
                    continue
                if "pdb" in t and isinstance(t["pdb"], str):
                    t["pdb"] = self._to_abs_if_needed(t["pdb"], base_dir, fallback_dir)
                    if not Path(t["pdb"]).exists():
                        raise FileNotFoundError(f"Template PDB not found: {t['pdb']}")
                if "cif" in t and isinstance(t["cif"], str):
                    t["cif"] = self._to_abs_if_needed(t["cif"], base_dir, fallback_dir)
                    if not Path(t["cif"]).exists():
                        raise FileNotFoundError(f"Template CIF not found: {t['cif']}")

        seqs = schema.get("sequences", [])
        if isinstance(seqs, list):
            for item in seqs:
                if not isinstance(item, dict):
                    continue
                for entity_type, payload in item.items():
                    if entity_type != "protein" or not isinstance(payload, dict):
                        continue
                    msa = payload.get("msa")
                    if isinstance(msa, str) and msa.lower() != "empty":
                        payload["msa"] = self._to_abs_if_needed(msa, base_dir, fallback_dir)
                        if not Path(payload["msa"]).exists():
                            raise FileNotFoundError(f"Protein MSA not found: {payload['msa']}")

        return schema

    def _render_yaml_text(self, sequence: str, drop_templates: bool = False) -> str:
        # Parse-template-then-dump to make relative file paths stable.
        data = yaml.safe_load(self._template_text)
        data = self._replace_placeholder(data, self.sequence_placeholder, sequence)
        if drop_templates and isinstance(data, dict):
            data = dict(data)
            data.pop("templates", None)
        data = self._normalize_template_paths(data)
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    def _run_boltz_predict_input(
        self,
        input_path: Path,
        out_dir: Path,
    ):
        self._ensure_model_loaded()

        from boltz.main import BoltzProcessedInput, process_inputs
        from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
        from boltz.data.types import Manifest
        from boltz.data.write.writer import BoltzWriter

        out_dir = out_dir / f"boltz_results_{input_path.stem}"
        out_dir.mkdir(parents=True, exist_ok=True)

        process_inputs(
            data=[input_path],
            out_dir=out_dir,
            ccd_path=self.cache_dir / "ccd.pkl",
            mol_dir=self.cache_dir / "mols",
            use_msa_server=False,
            msa_server_url="",
            msa_pairing_strategy="",
            boltz2=self.model == "boltz2",
            preprocessing_threads=1,
        )

        manifest = Manifest.load(out_dir / "processed" / "manifest.json")
        processed_dir = out_dir / "processed"

        processed = BoltzProcessedInput(
            manifest=manifest,
            targets_dir=processed_dir / "structures",
            msa_dir=processed_dir / "msa",
            constraints_dir=(
                (processed_dir / "constraints")
                if (processed_dir / "constraints").exists()
                else None
            ),
            template_dir=(
                (processed_dir / "templates")
                if (processed_dir / "templates").exists()
                else None
            ),
            extra_mols_dir=(
                (processed_dir / "mols") if (processed_dir / "mols").exists() else None
            ),
        )

        pred_writer = BoltzWriter(
            data_dir=processed.targets_dir,
            output_dir=out_dir / "predictions",
            output_format=self.output_format,
            boltz2=self.model == "boltz2",
        )

        data_module = Boltz2InferenceDataModule(
            manifest=processed.manifest,
            target_dir=processed.targets_dir,
            msa_dir=processed.msa_dir,
            mol_dir=self.cache_dir / "mols",
            num_workers=0,
            constraints_dir=processed.constraints_dir,
            template_dir=processed.template_dir,
            extra_mols_dir=processed.extra_mols_dir,
        )

        self._trainer.callbacks = [pred_writer]
        self._trainer.predict(
            self._model,
            datamodule=data_module,
            return_predictions=False,
        )

    def _run_boltz_predict(
        self,
        input_yaml: Path,
        run_dir: Path,
    ):
        self._run_boltz_predict_input(input_yaml, run_dir)

    def _extract_score(self, run_dir: Path, run_key: str) -> Tuple[float, dict]:
        result_root = run_dir / f"boltz_results_{run_key}" / "predictions" / run_key
        if not result_root.exists():
            produced = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())
            preview = "\n  - ".join(produced[:20]) if produced else "(no files)"
            raise FileNotFoundError(
                f"Boltz output folder not found: {result_root}\n"
                "Likely causes:\n"
                "1) template file paths (pdb/cif/msa) are invalid;\n"
                "2) preprocessing failed.\n"
                f"Produced files under run dir:\n  - {preview}\n"
            )
        candidates = sorted(result_root.glob(f"confidence_{run_key}_model_*.json"))
        if not candidates:
            candidates = sorted(result_root.glob("confidence_*_model_*.json"))

        if not candidates:
            raise FileNotFoundError(
                f"No `confidence` json found under {result_root}. "
                "Please verify template and boltz output."
            )

        score_json = candidates[0]
        payload = json.loads(score_json.read_text(encoding="utf-8"))
        metrics = self._confidence_metrics(payload)
        if self.score_field in payload:
            score_value = self._to_float_or_none(payload.get(self.score_field))
        elif self.score_field in metrics:
            score_value = self._to_float_or_none(metrics.get(self.score_field))
        else:
            available = sorted(set(list(payload.keys()) + list(metrics.keys()) + list(self._derived_score_fields)))
            raise KeyError(
                f"Score field `{self.score_field}` not found in {score_json}. "
                f"Available keys: {available}"
            )
        if score_value is None:
            raise ValueError(f"Score field `{self.score_field}` in {score_json} is not numeric.")
        return float(score_value), metrics

    def _find_prediction_structure(self, run_dir: Path, run_key: str) -> Optional[Path]:
        if run_key:
            result_root = run_dir / f"boltz_results_{run_key}" / "predictions" / run_key
            search_fn = result_root.glob
            if not result_root.exists():
                return None
        else:
            result_root = run_dir
            search_fn = result_root.rglob

        preferred_patterns = []
        fallback_patterns = []
        if self.output_format == "pdb":
            preferred_patterns = [f"{run_key}_model_*.pdb", "*_model_*.pdb"]
            fallback_patterns = [f"{run_key}_model_*.cif", f"{run_key}_model_*.mmcif", "*_model_*.cif", "*_model_*.mmcif"]
        else:
            preferred_patterns = [f"{run_key}_model_*.cif", f"{run_key}_model_*.mmcif", "*_model_*.cif", "*_model_*.mmcif"]
            fallback_patterns = [f"{run_key}_model_*.pdb", "*_model_*.pdb"]

        for pattern in preferred_patterns + fallback_patterns:
            matches = sorted(search_fn(pattern))
            if matches:
                return matches[0]
        return None

    def _predict_single_window_raw(self, sequence: str) -> float:
        if sequence in self._raw_score_cache:
            return self._raw_score_cache[sequence]
        if sequence in self._error_cache:
            raise RuntimeError(self._error_cache[sequence])

        input_yaml, run_key = self._build_input_yaml(sequence, drop_templates=False)
        run_dir = input_yaml.parent

        try:
            self._run_boltz_predict(input_yaml, run_dir)
        except Exception:
            if not self.allow_template_fallback:
                raise
            if self.verbose:
                print("[Boltz2ScorePredictor] first attempt failed; retrying without templates.")
            try:
                self._prune_sequence_extra_outputs(sequence)
            except Exception:
                pass
            input_yaml, run_key = self._build_input_yaml(sequence, drop_templates=True)
            run_dir = input_yaml.parent
            self._run_boltz_predict(input_yaml, run_dir)

        try:
            raw_score, metrics = self._extract_score(run_dir, run_key)
            structure_path = self._find_prediction_structure(run_dir, run_key)
            clean_sequence = self._clean_sequence(sequence)
            self._raw_score_cache[sequence] = raw_score
            self._raw_metrics_cache[sequence] = metrics
            self._sequence_run_info[clean_sequence] = {
                "run_key": run_key,
                "run_dir": str(run_dir.resolve()),
                "structure_path": str(structure_path.resolve()) if structure_path is not None else None,
            }
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            self._error_cache[sequence] = msg
            raise
        if self.verbose:
            print(f"[Boltz2ScorePredictor] {self.score_field}={raw_score:.6f} for len={len(sequence)}")
        return raw_score

    @staticmethod
    def _ordered_unique(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for item in items:
            if item and item not in seen:
                seen.add(item)
                out.append(item)
        return out

    def _batch_root(self, sequences: List[str]) -> Tuple[Path, Path, str, Dict[str, str]]:
        batch_key = "batch_" + hashlib.sha1("||".join(sequences).encode("utf-8")).hexdigest()[:16]
        batch_root = self.output_root / batch_key
        input_dir = batch_root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        run_keys = {}
        for sequence in sequences:
            run_key = f"seq_{hashlib.sha1(sequence.encode('utf-8')).hexdigest()[:16]}"
            run_keys[sequence] = run_key
            (input_dir / f"{run_key}.yaml").write_text(
                self._render_yaml_text(sequence, drop_templates=False),
                encoding="utf-8",
            )
        return batch_root, input_dir, input_dir.name, run_keys

    def _extract_score_from_prediction_dir(self, prediction_dir: Path, run_key: str) -> Tuple[float, dict]:
        candidates = sorted(prediction_dir.glob(f"confidence_{run_key}_model_*.json"))
        if not candidates:
            candidates = sorted(prediction_dir.glob("confidence_*_model_*.json"))
        if not candidates:
            raise FileNotFoundError(f"No `confidence` json found under {prediction_dir}.")
        score_json = candidates[0]
        payload = json.loads(score_json.read_text(encoding="utf-8"))
        metrics = self._confidence_metrics(payload)
        if self.score_field in payload:
            score_value = self._to_float_or_none(payload.get(self.score_field))
        elif self.score_field in metrics:
            score_value = self._to_float_or_none(metrics.get(self.score_field))
        else:
            available = sorted(set(list(payload.keys()) + list(metrics.keys()) + list(self._derived_score_fields)))
            raise KeyError(
                f"Score field `{self.score_field}` not found in {score_json}. "
                f"Available keys: {available}"
            )
        if score_value is None:
            raise ValueError(f"Score field `{self.score_field}` in {score_json} is not numeric.")
        return float(score_value), metrics

    def _find_prediction_structure_in_dir(self, prediction_dir: Path, run_key: str) -> Optional[Path]:
        if not prediction_dir.exists():
            return None
        if self.output_format == "pdb":
            patterns = [f"{run_key}_model_*.pdb", "*_model_*.pdb", f"{run_key}_model_*.cif", "*_model_*.cif", f"{run_key}_model_*.mmcif", "*_model_*.mmcif"]
        else:
            patterns = [f"{run_key}_model_*.cif", f"{run_key}_model_*.mmcif", "*_model_*.cif", "*_model_*.mmcif", f"{run_key}_model_*.pdb", "*_model_*.pdb"]
        for pattern in patterns:
            matches = sorted(prediction_dir.glob(pattern))
            if matches:
                return matches[0]
        return None

    def _predict_many_raw(self, sequences: List[str]) -> None:
        pending = [
            seq for seq in self._ordered_unique(sequences)
            if seq not in self._raw_score_cache and seq not in self._error_cache
        ]
        if not pending:
            return
        if len(pending) == 1:
            self._predict_single_window_raw(pending[0])
            return

        batch_root, input_dir, batch_input_name, run_keys = self._batch_root(pending)
        try:
            self._run_boltz_predict_input(input_dir, batch_root)
        except Exception:
            pass

        prediction_root = batch_root / f"boltz_results_{batch_input_name}" / "predictions"
        for sequence in pending:
            run_key = run_keys[sequence]
            prediction_dir = prediction_root / run_key
            try:
                raw_score, metrics = self._extract_score_from_prediction_dir(prediction_dir, run_key)
                structure_path = self._find_prediction_structure_in_dir(prediction_dir, run_key)
                self._raw_score_cache[sequence] = raw_score
                self._raw_metrics_cache[sequence] = metrics
                self._sequence_run_info[self._clean_sequence(sequence)] = {
                    "run_key": run_key,
                    "run_dir": str(prediction_dir.resolve()),
                    "structure_path": str(structure_path.resolve()) if structure_path is not None else None,
                }
            except Exception:
                self._predict_single_window_raw(sequence)

    def _infer_run_dir_from_sequence(self, sequence: str) -> Optional[Path]:
        clean = self._clean_sequence(sequence)
        if not clean:
            return None
        seq_hash = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16]
        candidates = [
            self.output_root / f"seq_{seq_hash}",
            self.output_root / f"seq_{seq_hash}_notpl",
        ]
        existing = [p for p in candidates if p.exists() and p.is_dir()]
        if not existing:
            return None
        # Prefer folder with latest modification time when both exist.
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return existing[0]

    def get_sequence_run_dir(self, sequence: str) -> Optional[Path]:
        clean = self._clean_sequence(sequence)
        if not clean:
            return None
        info = self._sequence_run_info.get(clean)
        if isinstance(info, dict):
            p = Path(info.get("run_dir", ""))
            if p.exists() and p.is_dir():
                return p
        return self._infer_run_dir_from_sequence(clean)

    def get_sequence_structure_path(self, sequence: str) -> Optional[Path]:
        clean = self._clean_sequence(sequence)
        if not clean:
            return None
        info = self._sequence_run_info.get(clean)
        if isinstance(info, dict):
            p_str = info.get("structure_path")
            if p_str:
                p = Path(p_str)
                if p.exists() and p.is_file():
                    return p
            run_key = info.get("run_key")
            run_dir_str = info.get("run_dir")
            if run_key and run_dir_str:
                p = self._find_prediction_structure(Path(run_dir_str), str(run_key))
                if p is not None:
                    return p

        run_dir = self.get_sequence_run_dir(clean)
        if run_dir is None:
            return None
        seq_hash = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16]
        for run_key in (f"seq_{seq_hash}", f"seq_{seq_hash}_notpl"):
            p = self._find_prediction_structure(run_dir, run_key)
            if p is not None:
                return p
        return self._find_prediction_structure(run_dir, "")

    def _attach_approx_haddock_details(self, selected_window: str, details: dict) -> None:
        # HADDOCK-style rescoring is optional and only runs on the structure of
        # the crop that ultimately represents this sequence in Boltz space.
        structure_path = self.get_sequence_structure_path(selected_window)
        details["predicted_structure_path"] = str(structure_path) if structure_path is not None else None
        if self.approx_haddock_scorer is None:
            details["haddock_status"] = "disabled"
            return
        if structure_path is None:
            details["haddock_status"] = "missing_structure"
            return

        try:
            approx_reward, approx_details = self.approx_haddock_scorer.score_complex_file(
                structure_path,
                sequence=selected_window,
                return_details=True,
            )
            details.update({
                "haddock_status": str(approx_details.get("status", "ok")),
                "approx_haddock_reward": float(approx_reward),
                "approx_haddock_score": float(approx_details.get("approx_haddock_score", 0.0)),
                "approx_haddock_stage": approx_details.get("score_stage"),
                "approx_haddock_stage_scores": approx_details.get("stage_scores", {}),
                "approx_haddock_reference_bonus": float(approx_details.get("reference_bonus", 0.0)),
            })
            for key in ("evdw", "eelec", "edesol", "eair", "bsa"):
                details[f"approx_haddock_{key}"] = float(approx_details.get(key, 0.0))
        except Exception as e:
            details["haddock_status"] = f"error:{type(e).__name__}"
            details["approx_haddock_error"] = str(e)
            if self.verbose:
                print(f"[Boltz2ScorePredictor] approx_haddock failed for len={len(selected_window)}: {type(e).__name__}: {e}")

    def mark_best_sequence(
        self,
        sequence: str,
        sample_index: int = 1,
        reward: Optional[float] = None,
        pred_score: Optional[float] = None,
    ) -> Optional[Path]:
        """
        Create an easy-to-find alias name for the best sequence's Boltz run folder.
        Returns alias path if successful, otherwise None.
        """
        run_dir = self.get_sequence_run_dir(sequence)
        if run_dir is None:
            return None

        seq_clean = self._clean_sequence(sequence)
        seq_hash = hashlib.sha1(seq_clean.encode("utf-8")).hexdigest()[:8]
        reward_tag = "na" if reward is None else f"{float(reward):.4f}".replace("-", "m")
        pred_tag = "na" if pred_score is None else f"{float(pred_score):.4f}".replace("-", "m")
        alias_name = f"BEST_sample{int(sample_index):03d}_reward_{reward_tag}_pred_{pred_tag}_{seq_hash}"
        alias_path = self.output_root / alias_name

        # [ROLLBACK MARKER] Previous mistaken change removed older sample aliases globally.
        # if self._current_best_alias_path is not None and self._current_best_alias_path != alias_path:
        #     self._remove_output_path(self._current_best_alias_path)
        # if alias_path.exists() or alias_path.is_symlink():
        #     self._remove_output_path(alias_path)
        # Restore per-sample behavior: only refresh the alias for the current sample.
        if alias_path.exists() or alias_path.is_symlink():
            self._remove_output_path(alias_path)

        try:
            os.symlink(str(run_dir), str(alias_path), target_is_directory=True)
        except Exception:
            alias_path.mkdir(parents=True, exist_ok=True)
            (alias_path / "RUN_DIR.txt").write_text(str(run_dir), encoding="utf-8")

        marker = run_dir / f"BEST_sample{int(sample_index):03d}.txt"
        marker.write_text(
            (
                f"sequence={seq_clean}\n"
                f"reward={reward}\n"
                f"pred_score={pred_score}\n"
                f"alias={alias_path}\n"
            ),
            encoding="utf-8",
        )
        return alias_path

    def _predict_single(self, sequence: str, target_len: Optional[int] = None, crop_mode: Optional[str] = None):
        # Boltz is evaluated crop-by-crop, then we attach structure-based
        # rescoring to the crop that best represents the sequence.
        target_len = self.target_len if target_len is None else int(target_len)
        crop_mode = self.crop_mode if crop_mode is None else crop_mode
        windows, starts, clean_seq = self._get_windows(sequence, target_len, crop_mode)
        scores = np.array([self._predict_single_window_raw(window) for window in windows], dtype=np.float32)

        score_max = float(np.max(scores)) if len(scores) > 0 else -1e9
        score_mean = float(np.mean(scores)) if len(scores) > 0 else -1e9
        score_std = float(np.std(scores)) if len(scores) > 0 else 0.0
        selected_idx = int(np.argmax(scores)) if len(scores) > 0 else 0
        if crop_mode == "sliding_mean":
            pred_value = score_mean
        elif crop_mode == "sliding_hybrid":
            pred_value = 0.7 * score_max + 0.3 * score_mean
        else:
            pred_value = score_max

        selected_window = windows[selected_idx] if windows else ""
        selected_metrics = self._raw_metrics_cache.get(selected_window, {})
        details = {
            "raw_seq": clean_seq,
            "target_len": target_len,
            "crop_mode": crop_mode,
            "n_windows": len(windows),
            "selected_start": int(starts[selected_idx]) if starts else 0,
            "selected_window": selected_window,
            "selected_score": float(scores[selected_idx]) if len(scores) > 0 else pred_value,
            "selected_raw_score": float(scores[selected_idx]) if len(scores) > 0 else None,
            "score_max": score_max,
            "score_mean": score_mean,
            "score_std": score_std,
            "selected_metric_name": self.score_field,
            "rna_chain_ids": self.rna_chain_ids,
            "protein_chain_ids": self.protein_chain_ids,
        }
        if isinstance(selected_metrics, dict):
            details.update(selected_metrics)
        self._attach_approx_haddock_details(selected_window, details)
        return float(pred_value), details

    def _predict_many(self, sequences: List[str], target_len: Optional[int] = None, crop_mode: Optional[str] = None):
        target_len = self.target_len if target_len is None else int(target_len)
        crop_mode = self.crop_mode if crop_mode is None else crop_mode
        if crop_mode in {"sliding_max", "sliding_mean", "sliding_hybrid"}:
            return [self._predict_single(seq, target_len=target_len, crop_mode=crop_mode) for seq in sequences]

        prepared = []
        windows = []
        for sequence in sequences:
            seq = self._clean_sequence(sequence)
            window_list, starts, clean_seq = self._get_windows(seq, target_len, crop_mode)
            selected_window = window_list[0] if window_list else ""
            prepared.append((clean_seq, selected_window, int(starts[0]) if starts else 0))
            windows.append(selected_window)

        self._predict_many_raw(windows)

        results = []
        for clean_seq, selected_window, selected_start in prepared:
            pred_value = float(self._raw_score_cache[selected_window])
            selected_metrics = self._raw_metrics_cache.get(selected_window, {})
            details = {
                "raw_seq": clean_seq,
                "target_len": target_len,
                "crop_mode": crop_mode,
                "n_windows": 1,
                "selected_start": selected_start,
                "selected_window": selected_window,
                "selected_score": pred_value,
                "selected_raw_score": pred_value,
                "score_max": pred_value,
                "score_mean": pred_value,
                "score_std": 0.0,
                "selected_metric_name": self.score_field,
                "rna_chain_ids": self.rna_chain_ids,
                "protein_chain_ids": self.protein_chain_ids,
            }
            structure_path = self.get_sequence_structure_path(selected_window)
            details["predicted_structure_path"] = str(structure_path) if structure_path is not None else None
            if isinstance(selected_metrics, dict):
                details.update(selected_metrics)
            results.append((pred_value, details))
        return results

    def predict(
        self,
        sequence: Union[str, List[str]],
        target_len: Optional[int] = None,
        crop_mode: Optional[str] = None,
        return_details: bool = False,
    ):
        if isinstance(sequence, str):
            pred_value, details = self._predict_single(sequence, target_len=target_len, crop_mode=crop_mode)
            print(
                f"Predicted {self.score_name} ({details['crop_mode']}, windows={details['n_windows']}):",
                pred_value,
            )
            if return_details:
                return pred_value, details
            return pred_value

        batched_results = self._predict_many(list(sequence), target_len=target_len, crop_mode=crop_mode)
        pred_values = [pred_value for pred_value, _details in batched_results]
        all_details = [_details for _pred_value, _details in batched_results]

        if return_details:
            return pred_values, all_details
        return pred_values
