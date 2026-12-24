"""Run the changed parts of the training notebooks on small made-up data.

The definitions are taken from the notebooks themselves: which roles are trained,
the fixed number of epochs, the validation floors, the export of the last step,
and the model checks of the submission notebook. The MIST tests need the source
folder that pipeline/3_prepare_models/prepare_sources.py writes; set
CASMI_MIST_DATASET if it is somewhere else. They are skipped without it.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
MIST_DATASET = Path(
    os.environ.get("CASMI_MIST_DATASET", ROOT / "data/inputs/casmi-mist-v1")
)
# The MIST trained without the evaluation molecules (exp035), whose scores the
# ranker weights were fitted on.
EXP035_MIST_SHA256 = "911025728fa95bdb6a324198701c44a7b13d15ec94a351af538c6eca954b3583"
PATHS = {
    "ffn": ROOT / "pipeline/4_train/ffn/casmi26-exp063-ffn.ipynb",
    "cache": ROOT / "pipeline/4_train/mist_cache/casmi26-exp063-mist-cache.ipynb",
    "mist": ROOT / "pipeline/4_train/mist/casmi26-exp063-mist.ipynb",
    "submit": ROOT / "pipeline/5_submission/casmi26-exp069.ipynb",
}
# The submission's cells up to the FFN loader; the ranker cell later redefines
# load_models, so the FFN loader is checked in this smaller namespace.
SUBMIT_EARLY_CELLS = ("90d49b68", "afafd5c6", "afc08843")


def import_script(name: str, path: Path) -> ModuleType:
    """Import a script by path under a test-only module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def notebook(path: Path) -> dict:
    """Read a notebook as JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    """Return a file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def ce() -> ModuleType:
    """Load the evaluation foundation under an isolated name."""
    return import_script(
        "casmi_eval_notebook_tests", ROOT / "pipeline/2_build_eval/casmi_eval.py"
    )


def config_class(book: dict) -> type:
    """Load just the FFN notebook's Config, whose cell also sets up logging."""
    for cell in book["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for node in ast.parse(source).body:
            if isinstance(node, ast.ClassDef) and node.name == "Config":
                namespace = {"dataclass": dataclasses.dataclass, "Path": Path}
                segment = ast.get_source_segment(source, node)
                exec("@dataclass\n" + segment, namespace)
                return namespace["Config"]
    raise AssertionError("Notebook has no Config class")


def run_cells(name: str, book: dict, ce: ModuleType, ids: tuple | None) -> dict:
    """Execute a notebook's function cells (or the listed ones) in a new module."""
    module = ModuleType(f"notebook_test_{name}")
    sys.modules[module.__name__] = module
    module.ce = ce
    for index, cell in enumerate(book["cells"]):
        tags = cell["metadata"].get("tags", [])
        if ("functions" in tags and ids is None) or cell["id"] in (ids or ()):
            code = compile("".join(cell["source"]), f"{name}-{index}", "exec")
            exec(code, module.__dict__)
    return module.__dict__


@pytest.fixture(scope="module")
def functions(ce: ModuleType) -> dict[str, dict]:
    """Definitions of each notebook."""
    books = {name: notebook(path) for name, path in PATHS.items()}
    result = {name: run_cells(name, book, ce, None) for name, book in books.items()}
    result["ffn"]["Config"] = config_class(books["ffn"])
    result["submit_early"] = run_cells(
        "submit_early", books["submit"], ce, SUBMIT_EARLY_CELLS
    )
    return result


@pytest.fixture(scope="module", autouse=True)
def quiet_cpu():
    """Keep small CPU checks from oversubscribing threads or logging RDKit noise."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(4, before))
    RDLogger.DisableLog("rdApp.*")
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def mist(functions: dict[str, dict], tmp_path_factory) -> Path:
    """Put the pinned upstream MIST on the path, as the notebooks do."""
    if not MIST_DATASET.is_dir():
        pytest.skip("The local MIST source (casmi-mist-v1) is unavailable")
    functions["cache"]["add_mist_to_path"](
        MIST_DATASET, tmp_path_factory.mktemp("mist")
    )
    functions["cache"]["extend_mist_for_casmi"]()
    import mist as package

    return Path(package.__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# The notebook files.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(PATHS))
def test_notebooks_hold_code_but_no_results(name: str) -> None:
    """Every cell compiles, and no output or execution count is published."""
    book = notebook(PATHS[name])
    assert set(book["metadata"]) == {"kernelspec", "language_info"}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile("".join(cell["source"]), cell["id"], "exec")
    howto = "".join(book["cells"][2]["source"])
    assert howto.startswith("## How to Run on Kaggle")
    for line in ("rdkit==2026.3.3", "polars==1.44.2", "pyarrow==25.0.1"):
        assert f"pip install {line}" in howto


def test_kernel_metadata() -> None:
    """Each notebook is private and offline, and reads the earlier outputs."""
    user = "<kaggle-username>/"
    metadata = {
        name: json.loads((path.parent / "kernel-metadata.json").read_text())
        for name, path in PATHS.items()
    }
    for name, values in metadata.items():
        assert values["is_private"] == "true"
        assert values["enable_internet"] == "false"
        assert values["code_file"] == PATHS[name].name == values["title"] + ".ipynb"
        assert values["id"] == user + values["title"]
    assert metadata["ffn"]["dataset_sources"] == [user + "casmi-eval-v1"]
    assert metadata["cache"]["dataset_sources"] == [
        user + "casmi-eval-v1",
        user + "casmi-mist-v1",
    ]
    assert metadata["cache"]["enable_gpu"] == "false"
    assert metadata["mist"]["kernel_sources"] == [metadata["cache"]["id"]]
    assert metadata["submit"]["kernel_sources"] == [
        metadata["ffn"]["id"],
        metadata["mist"]["id"],
    ]
    for name in ("ffn", "mist", "submit"):
        assert metadata[name]["machine_shape"] == "NvidiaTeslaT4"


# ---------------------------------------------------------------------------
# FFN.
# ---------------------------------------------------------------------------
def selection_fixture(ce: ModuleType, tmp_path: Path) -> tuple[Path, Any]:
    """Four structures, one per role, plus rows every role must exclude."""
    smiles = ["CCO", "CCCO", "CCCCO", "CCCCCO"]
    keys = [ce.official_key(value) for value in smiles]
    key_map = pl.DataFrame({"normalized_smiles": smiles, "key": keys})
    splits = pl.DataFrame({"key": keys, "role": ["fit", "val", "eval", "held_out"]})
    rows = [
        {
            "normalized_smiles": value,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "precursor_mz": 60.0,
            "ms2_mzs": [20.0],
            "ms2_normalized_intensities": [1.0],
        }
        for value in smiles
    ]
    rows += [
        rows[0] | {"adduct": "[M-H]-", "ionization_mode": "negative"},
        rows[1] | {"adduct": "[M-H]-", "ionization_mode": "negative"},
        rows[0] | {"adduct": "[2M+H]+"},
        rows[0] | {"precursor_mz": 1200.1},
        rows[0] | {"ms2_mzs": [9.0, 100.0], "ms2_normalized_intensities": [1.0, 1.0]},
        rows[0] | {"ms2_normalized_intensities": [0.0]},
    ]
    train_path = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(train_path)
    empty = pl.DataFrame()
    return train_path, ce.Tables(key_map, empty, empty, splits, empty, empty)


def small_config(functions: dict[str, dict], **values) -> Any:
    """The FFN Config at a size that trains in milliseconds."""
    config = functions["ffn"]["Config"]()
    config.max_mz, config.hidden_channels, config.fp_size = 4, 8, 8
    config.learning_rate, config.batch_size = 0.03, 8
    for name, value in values.items():
        setattr(config, name, value)
    return config


def test_ffn_config_and_reference(functions: dict[str, dict]) -> None:
    """exp029's settings with fixed lengths and floors 0.01 below its best."""
    config = functions["ffn"]["Config"]()
    assert config.experiment_id == "exp063"
    assert (config.positive_epochs, config.negative_epochs) == (37, 33)
    assert not hasattr(config, "max_epochs") and not hasattr(config, "patience")
    best = functions["ffn"]["EXP029_BEST_VAL_COSINE"]
    for mode in ("positive", "negative"):
        floor = getattr(config, f"{mode}_val_floor")
        assert best[mode] - 0.01 - 1e-4 < floor <= best[mode] - 0.01
    settings = (1160, 10.0, 1200.0, 4096, 512, 0.0, 1e-4, 64, 0)
    assert (
        config.max_mz,
        config.min_mz,
        config.max_precursor_mz,
        config.fp_size,
        config.hidden_channels,
        config.dropout,
        config.learning_rate,
        config.batch_size,
        config.seed,
    ) == settings
    assert functions["ffn"]["TRAIN_ROLES"] == ("fit", "eval", "held_out")


def test_ffn_selects_the_training_roles_and_val(
    functions: dict[str, dict], ce: ModuleType, tmp_path: Path
) -> None:
    """fit, eval and held_out are selected for training, val for the check."""
    f = functions["ffn"]
    config = f["Config"]()
    train_path, tables = selection_fixture(ce, tmp_path)
    selected = f["select_training_rows"](train_path, tables, config).collect()
    assert selected["row_idx"].to_list() == [0, 1, 2, 3, 4, 5]
    assert selected["role"].to_list() == [
        "fit",
        "val",
        "eval",
        "held_out",
        "fit",
        "val",
    ]
    positive = f["select_training_rows"](train_path, tables, config, "positive")
    assert positive.collect().height == 4


def toy_data(roles: list[str]) -> dict[str, Any]:
    """One easy sparse target shared by all rows, with one structure per role."""
    size = len(roles)
    x = sparse.csr_matrix(np.tile([1.0, 0.5, 0.0, 0.0], (size, 1)), dtype=np.float32)
    target = sparse.csr_matrix(
        ([1.0, 1.0], ([0, 0], [0, 2])), shape=(1, 8), dtype=np.float32
    )
    return {
        "X": x,
        "targets": target,
        "target_index": np.zeros(size, dtype=np.int64),
        "roles": np.asarray(roles),
        "metadata": pl.DataFrame({"role": roles, "key": [f"k_{r}" for r in roles]}),
    }


ROLES = ["fit"] * 8 + ["eval"] * 4 + ["held_out"] * 4 + ["val"] * 8


def test_ffn_trains_fixed_epochs_and_saves_the_last(
    functions: dict[str, dict], tmp_path: Path
) -> None:
    """No early stop on a flat val; the saved weights are the final model's."""
    f = functions["ffn"]
    flat = small_config(functions, learning_rate=0.0, positive_epochs=5)
    _, result = f["train_model"](toy_data(ROLES), flat, "cpu", None, "positive")
    assert [row["epoch"] for row in result["history"]] == [1, 2, 3, 4, 5]
    config = small_config(functions, positive_epochs=3)
    model, result = f["train_model"](
        toy_data(ROLES), config, "cpu", tmp_path / "w.pt", "positive"
    )
    assert result["epochs"] == len(result["history"]) == 3
    assert result["final_val_cosine"] == result["history"][-1]["val_cosine"]
    saved = torch.load(tmp_path / "w.pt", map_location="cpu", weights_only=True)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(saved[name], value, rtol=0, atol=0)
    shorter = small_config(functions, positive_epochs=2)
    earlier, _ = f["train_model"](toy_data(ROLES), shorter, "cpu", None, "positive")
    assert any(
        not torch.equal(a, b)
        for a, b in zip(earlier.parameters(), model.parameters(), strict=True)
    )
    assert (result["train_rows"], result["val_rows"]) == (16, 8)
    assert (result["train_structures"], result["val_structures"]) == (3, 1)
    assert result["rows_by_role"] == {
        "fit": {"rows": 8, "structures": 1},
        "eval": {"rows": 4, "structures": 1},
        "held_out": {"rows": 4, "structures": 1},
        "val": {"rows": 8, "structures": 1},
    }
    assert result["reference_val_cosine"] == f["EXP029_BEST_VAL_COSINE"]["positive"]
    for floor, passed in ((-1.0, True), (2.0, False)):
        config = small_config(functions, positive_epochs=1, positive_val_floor=floor)
        _, result = f["train_model"](toy_data(ROLES), config, "cpu", None, "positive")
        assert result["passed"] is passed and result["val_floor"] == floor


def test_ffn_needs_training_rows(functions: dict[str, dict]) -> None:
    """A mode with only val rows stops instead of training on nothing."""
    config = small_config(functions, positive_epochs=1)
    with pytest.raises(ValueError, match="training and val"):
        functions["ffn"]["train_model"](
            toy_data(["val"] * 4), config, "cpu", None, "positive"
        )


def test_ffn_manifest_is_complete_only_above_the_floors(
    functions: dict[str, dict], ce: ModuleType, tmp_path: Path
) -> None:
    """Both modes train; a val below its floor makes the run failed, weights kept."""
    f, submit = functions["ffn"], functions["submit_early"]
    train_path, tables = selection_fixture(ce, tmp_path)
    config = f["Config"](hidden_channels=8, positive_epochs=1, negative_epochs=1)
    config.positive_val_floor = config.negative_val_floor = -1.0
    model_dir = tmp_path / "input/ffn/exp063/model"
    manifest = f["train_all"](train_path, tables, config, model_dir, "cpu")
    written = json.loads((model_dir / "train_manifest.json").read_text())
    assert manifest["status"] == written["status"] == "complete"
    assert written["experiment_id"] == "exp063"
    assert written["train_roles"] == ["fit", "eval", "held_out"]
    assert written["config"]["positive_epochs"] == 1
    positive, negative = written["modes"]["positive"], written["modes"]["negative"]
    assert (positive["train_rows"], positive["val_rows"]) == (3, 1)
    assert (negative["train_rows"], negative["val_rows"]) == (1, 1)
    assert positive["rows_by_role"]["held_out"] == {"rows": 1, "structures": 1}
    models, loaded = submit["load_models"](model_dir)
    assert set(models) == {"positive", "negative"} and loaded == written
    found = submit["find_model_dir"](tmp_path / "input", "exp063")
    assert found == model_dir.resolve()

    config.positive_val_floor = 2.0
    failed_dir = tmp_path / "failed/exp063/model"
    failed = f["train_all"](train_path, tables, config, failed_dir, "cpu")
    assert failed["status"] == "failed"
    assert failed["reason"] == "val_below_floor: positive"
    assert (failed_dir / "ffn_positive.pt").is_file()
    assert (failed_dir / "ffn_negative.pt").is_file()
    with pytest.raises(ValueError, match="exp063"):
        submit["load_models"](failed_dir)
    old = json.loads((model_dir / "train_manifest.json").read_text())
    old["experiment_id"] = "exp029"
    (model_dir / "train_manifest.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="exp063"):
        submit["load_models"](model_dir)


# ---------------------------------------------------------------------------
# MIST cache.
# ---------------------------------------------------------------------------
def mist_source_rows(ce: ModuleType, adducts: dict) -> tuple:
    """Every adduct of four structures (one per role), plus excluded rows."""
    smiles = ["CCO", "CCCO", "CCCCO", "CCCCCO"]
    key_map = pl.DataFrame(
        {"normalized_smiles": smiles, "key": [ce.official_key(s) for s in smiles]}
    )
    splits = key_map.select("key").with_columns(
        pl.Series("role", ["fit", "val", "eval", "held_out"])
    )
    fragment = Descriptors.ExactMolWt(Chem.MolFromSmiles("C=C"))
    rows = []
    for value in smiles:
        mol = Chem.MolFromSmiles(value)
        for adduct in adducts:
            shift = ce.ADDUCT_SHIFT[adduct]
            rows.append(
                {
                    "normalized_smiles": value,
                    "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
                    "adduct": adduct,
                    "precursor_mz": Descriptors.ExactMolWt(mol) + shift,
                    "ms2_mzs": [fragment + shift],
                    "ms2_normalized_intensities": [1.0],
                }
            )
    rows += [
        {**rows[0], "adduct": "unknown"},
        {**rows[0], "precursor_mz": 1201.0},
        {**rows[0], "normalized_smiles": "unmapped"},
    ]
    return pl.DataFrame(rows), key_map, splits


def test_cache_selection_keeps_training_roles_and_val(
    functions: dict[str, dict], ce: ModuleType
) -> None:
    """eval and held_out are no longer excluded; only the real exclusions remain."""
    f = functions["cache"]
    frame, key_map, splits = mist_source_rows(ce, f["CASMI_TO_MIST_ADDUCT"])
    frame = frame.with_row_index("row_idx")
    selected, excluded = f["select_training_rows"](frame, key_map, splits, 1200.0)
    counts = dict(selected.group_by("role").len().iter_rows())
    assert counts == {"fit": 10, "val": 10, "eval": 10, "held_out": 10}
    assert excluded == {
        "unsupported_adduct": 1,
        "precursor_mz": 1,
        "unmapped_structure": 1,
    }
    assert f["Config"]().experiment_id == "exp063"


def test_cache_puts_training_roles_in_train_and_val_in_val(
    functions: dict[str, dict], mist: Path, ce: ModuleType, tmp_path: Path
) -> None:
    """The real spawn build: train has fit, eval and held_out; val has val."""
    f = functions["cache"]
    frame, key_map, splits = mist_source_rows(ce, f["CASMI_TO_MIST_ADDUCT"])
    path = tmp_path / "train.parquet"
    frame.write_parquet(path)
    config = f["Config"](
        working_dir=tmp_path, train_path=path, n_workers=1, rows_per_part=16
    )
    manifest = f["build_cache"](config, key_map, splits, mist, {})
    assert manifest["status"] == "complete"
    assert manifest["train_roles"] == ["fit", "eval", "held_out"]
    assert manifest["rows"] == {"train": 30, "val": 10}
    assert manifest["excluded"] == {
        "no_subformula": 0,
        "precursor_mz": 1,
        "unmapped_structure": 1,
        "unsupported_adduct": 1,
    }
    root = tmp_path / "exp063/cache"
    role_of = dict(splits.iter_rows())
    for split, roles in (("train", {"fit", "eval", "held_out"}), ("val", {"val"})):
        parts = sorted((root / "casmi26" / split).glob("part_*"))
        keys = np.concatenate([np.load(part / "structure_ids.npy") for part in parts])
        assert {role_of[key] for key in keys.tolist()} == roles
    assert functions["mist"]["find_cache_dir"](tmp_path) == root.resolve()


# ---------------------------------------------------------------------------
# MIST training.
# ---------------------------------------------------------------------------
def train_mist_steps(
    functions: dict[str, dict],
    tmp_path: Path,
    mean_tanimoto: float = 0.39,
    collapse_at: int | None = None,
    export_collapsed: bool = False,
) -> tuple[dict, list, list]:
    """Drive the training state machine with synthetic chunks and export."""
    f = functions["mist"]
    config = f["Config"]()
    state = f["resume_state"](
        tmp_path / "input",
        tmp_path / "work",
        tmp_path / "cache",
        tmp_path / "src",
        config,
        "Tesla T4",
    )
    calls, saved = [], []

    def run(variant: str, before: int, target: int) -> dict:
        calls.append((variant, before, target))
        return {
            "step": target,
            "best_step": target,
            "best_mean_tanimoto": mean_tanimoto,
            "mean_tanimoto": mean_tanimoto,
            "collapsed": target == collapse_at,
        }

    def finalize(variant: str) -> dict:
        return {
            "exported_step": config.max_steps,
            "exported_from": "last.pt",
            "checkpoint_sha256": "0" * 64,
            "export_check": {"collapsed": export_collapsed},
        }

    result = f["advance_training"](
        state,
        config,
        run,
        finalize,
        lambda current: saved.append(copy.deepcopy(current)),
        lambda: 0.0,
    )
    return result, calls, saved


def test_mist_config_and_reference(functions: dict[str, dict]) -> None:
    """exp035's lengths and fallback settings, with the floor 0.01 below exp035."""
    f = functions["mist"]
    config = f["Config"]()
    assert config.experiment_id == "exp063"
    assert (config.max_steps, config.chunk_steps) == (30_000, 3_000)
    assert (config.fallback_learning_rate, config.fallback_warmup_steps) == (
        1e-4,
        2_000,
    )
    assert config.val_floor == 0.3759
    reference = f["EXP035_VAL_MEAN_TANIMOTO"]
    assert reference - 0.01 - 1e-4 < config.val_floor <= reference - 0.01


@pytest.mark.parametrize(
    "mean_tanimoto,status,reason",
    [(0.39, "complete", None), (0.3759, "complete", None), (0.37, "failed", "val")],
)
def test_mist_starts_with_fallback_and_checks_the_floor(
    functions: dict[str, dict],
    tmp_path: Path,
    mean_tanimoto: float,
    status: str,
    reason: str | None,
) -> None:
    """Ten fallback chunks; the val at 30,000 steps decides complete or failed."""
    result, calls, saved = train_mist_steps(functions, tmp_path, mean_tanimoto)
    assert calls == [("fallback", s, s + 3000) for s in range(0, 30000, 3000)]
    assert result["status"] == saved[-1]["status"] == status
    assert result.get("reason") == ("val_below_floor" if reason else None)
    assert result["val_mean_tanimoto"] == mean_tanimoto
    assert result["val_floor"] == 0.3759
    assert result["exported_step"] == 30000


@pytest.mark.parametrize("collapse_at,chunks", [(3000, 1), (15000, 5)])
def test_mist_collapse_fails_without_switching(
    functions: dict[str, dict], tmp_path: Path, collapse_at: int, chunks: int
) -> None:
    """A collapse at any check stops as failed; the original setting never runs."""
    result, calls, _ = train_mist_steps(functions, tmp_path, collapse_at=collapse_at)
    assert result["status"] == "failed" and result["reason"] == "collapse_check"
    assert len(calls) == chunks and {call[0] for call in calls} == {"fallback"}
    assert "exported_step" not in result


def test_mist_export_collapse_fails(functions: dict[str, dict], tmp_path: Path) -> None:
    """The exported weights' own collapse check still decides first."""
    result, _, _ = train_mist_steps(functions, tmp_path, export_collapsed=True)
    assert result["status"] == "failed"
    assert result["reason"] == "export_collapse_check"


def test_mist_training_config(functions: dict[str, dict], tmp_path: Path) -> None:
    """The upstream noaug settings, except fp32, the gentler start and the paths."""
    f = functions["mist"]
    config = f["training_config"](
        tmp_path / "src",
        tmp_path / "cache",
        tmp_path / "work",
        f["Config"](),
        "fallback",
    )
    upstream = yaml.safe_load(f["ORIGINAL_MSG_YAML"])
    for section in ("model", "loss", "augmentation", "seed"):
        assert config[section] == upstream[section], section
    assert config["optimizer"] == upstream["optimizer"] | {
        "learning_rate": 1e-4,
        "warmup_steps": 2000,
    }
    assert config["train"] == upstream["train"] | {
        "precision": "fp32",
        "expected_parameter_count": f["PARAMETER_COUNT"],
        "retain_endpoint_checkpoint": False,
        "output_dir": str(tmp_path / "work/run_fallback"),
    }
    assert config["experiment"]["name"] == "casmi26_exp063_fallback"
    source = config["data"]["training_sources"][0]
    assert source["cache"] == str(tmp_path / "cache/casmi26/train")
    assert source["batch_size"] == 77
    assert config["data"]["validation_source"]["cache"] == str(
        tmp_path / "cache/casmi26/val"
    )


def test_mist_exports_last_pt_at_the_final_step(
    functions: dict[str, dict], tmp_path: Path
) -> None:
    """The release holds last.pt's EMA and step; another step is refused."""
    f = functions["mist"]
    weights = {"layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    last = tmp_path / "run_fallback/last.pt"
    last.parent.mkdir()
    torch.save(
        {
            "step": 30000,
            "ema_model": weights,
            "model": {"layer.weight": torch.zeros(2, 3)},
            "config": {"model": {"hidden_size": 16}},
            "best_validation_tanimoto": 0.39,
        },
        last,
    )
    output = tmp_path / "model/mist_casmi26.ckpt"
    info = f["export_checkpoint"](last, output, ["[M+H]+"], 30000)
    assert info == {
        "exported_step": 30000,
        "exported_from": "last.pt",
        "checkpoint_sha256": sha256(output),
    }
    payload = torch.load(output, map_location="cpu", weights_only=True)
    assert set(payload) == {
        "checkpoint_kind",
        "step",
        "ema_model",
        "config",
        "ion_lst",
        "source_checkpoint_sha256",
    }
    assert payload["checkpoint_kind"] == "casmi26_mist_ema"
    assert payload["step"] == 30000 and payload["ion_lst"] == ["[M+H]+"]
    assert payload["source_checkpoint_sha256"] == sha256(last)
    torch.testing.assert_close(
        payload["ema_model"]["layer.weight"], weights["layer.weight"]
    )
    with pytest.raises(ValueError, match="fixed final step"):
        f["export_checkpoint"](last, tmp_path / "other.ckpt", ["[M+H]+"], 29999)


def test_mist_finds_only_its_own_paused_output(
    functions: dict[str, dict], tmp_path: Path
) -> None:
    """An exp035 output attached by mistake is not resumed."""
    root = tmp_path / "input/old/exp035/model"
    root.mkdir(parents=True)
    paused = {"experiment_id": "exp035", "status": "paused", "variant": "fallback"}
    (root / "mist_train_manifest.json").write_text(json.dumps(paused))
    f = functions["mist"]
    state = f["resume_state"](
        tmp_path / "input",
        tmp_path / "work",
        tmp_path / "cache",
        tmp_path / "src",
        f["Config"](),
        "Tesla T4",
    )
    assert state["variant"] == "fallback" and state["finished_step"] == 0


# ---------------------------------------------------------------------------
# Submission.
# ---------------------------------------------------------------------------
def test_submission_reads_only_the_exp063_mist(
    functions: dict[str, dict], mist: Path, tmp_path: Path
) -> None:
    """The manifest gate takes exp063 (then checks the digest) and refuses exp035."""
    f = functions["submit_early"]
    model_dir = tmp_path / "exp063/model"
    model_dir.mkdir(parents=True)
    (model_dir / "mist_casmi26.ckpt").write_bytes(b"not the recorded checkpoint")
    manifest = {
        "status": "complete",
        "experiment_id": "exp063",
        "finished_step": 30000,
        "parameter_count": f["PARAMETER_COUNT"],
        "source_commit": f["MIST_COMMIT"],
        "ion_lst": f["extend_mist_for_casmi"](),
        "export_check": {"collapsed": False},
        "checkpoint_sha256": "0" * 64,
    }
    path = model_dir / "mist_train_manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="digest"):
        f["load_trained_mist"](model_dir, torch.device("cpu"))
    path.write_text(json.dumps(manifest | {"experiment_id": "exp035"}))
    with pytest.raises(ValueError, match="approved complete exp063"):
        f["load_trained_mist"](model_dir, torch.device("cpu"))


def ranker_files(f: dict, folder: Path, mist_sha256: str) -> None:
    """Write exp050's three rankers and their manifest."""
    folder.mkdir(parents=True)
    for name, run, features in (
        ("ranker.json", "exp050", f["FEATURES"]),
        ("ranker_exp043.json", "exp043", f["EXP043_FEATURES"]),
        ("ranker_exp036.json", "exp036", f["EXP036_FEATURES"]),
    ):
        ranker = {
            "experiment_id": run,
            "status": "complete",
            "features": features,
            "clues": f["CLUES"],
            "mass_ppm_divisor": 10,
            "mist": {"checkpoint_sha256": mist_sha256},
            "full_model": {"weights": [0.0]},
        }
        (folder / name).write_text(json.dumps(ranker))
    pl.DataFrame({"value": [1.0]}).write_parquet(folder / "device_check.parquet")
    manifest = {
        "experiment_id": "exp050",
        "status": "complete",
        "sha256": {name: sha256(folder / name) for name in f["MODEL_FILES"]},
        "glacier_package": f["GLACIER_FILES"],
    }
    (folder / "model_manifest.json").write_text(json.dumps(manifest))


def within_ranker_files(f: dict, folder: Path, mist_sha256: str) -> dict:
    """Write exp054's ranker and return its manifest."""
    folder.mkdir(parents=True)
    size = len(f["WITHIN_FEATURES"])
    ranker = {
        "experiment_id": "exp054",
        "status": "complete",
        "features": f["WITHIN_FEATURES"],
        "within_points": list(f["WITHIN_POINTS"]),
        "clues": f["CLUES"],
        "mass_ppm_divisor": 10,
        "mist": {"checkpoint_sha256": mist_sha256},
        "glacier": {"package": f["GLACIER_FILES"]},
        "full_model": {"w1": [0.0] * size, "w2": [0.0] * size},
    }
    (folder / "ranker.json").write_text(json.dumps(ranker))
    return {
        "features": f["WITHIN_FEATURES"],
        "gate_columns": f["GATE_COLUMNS"],
        "sha256": {"ranker.json": sha256(folder / "ranker.json")},
    }


def test_rankers_are_checked_against_exp035_mist(
    functions: dict[str, dict], tmp_path: Path
) -> None:
    """Rankers trained with exp035's MIST load next to the rebuilt MIST, others not."""
    f = functions["submit"]
    assert f["RANKER_MIST_SHA256"] == EXP035_MIST_SHA256
    rebuilt = {"checkpoint_sha256": "1" * 64, "experiment_id": "exp063"}
    ranker_files(f, tmp_path / "exp050", EXP035_MIST_SHA256)
    models = f["load_models"](tmp_path / "exp050", rebuilt)
    assert {"exp050", "exp043", "exp036", "check", "manifest"} <= set(models)
    ranker_files(f, tmp_path / "other050", rebuilt["checkpoint_sha256"])
    with pytest.raises(ValueError, match="Incompatible"):
        f["load_models"](tmp_path / "other050", rebuilt)
    manifest = within_ranker_files(f, tmp_path / "exp054", EXP035_MIST_SHA256)
    model = f["load_within_ranker"](tmp_path / "exp054", manifest, rebuilt)
    assert len(model["w1"]) == len(f["WITHIN_FEATURES"])
    other = within_ranker_files(f, tmp_path / "other054", rebuilt["checkpoint_sha256"])
    with pytest.raises(ValueError, match="Incompatible exp054"):
        f["load_within_ranker"](tmp_path / "other054", other, rebuilt)


def test_submission_records_the_rebuilt_models() -> None:
    """run_check.json gets the manifests' digests and the val checks."""
    cells = {c["id"]: "".join(c["source"]) for c in notebook(PATHS["submit"])["cells"]}
    setup, check = cells["89f97e06"], cells["ddb56135"]
    assert 'find_model_dir(config.input_root, "exp063")' in setup
    assert 'find_mist_model_dir(config.input_root, "exp063")' in setup
    for name in (
        "ffn_manifest_sha256",
        "ffn_val_cosine",
        "mist_manifest_sha256",
        "mist_checkpoint_sha256",
        "mist_val_mean_tanimoto",
        "ranker_mist_sha256",
    ):
        assert f"    {name}=" in check, name
