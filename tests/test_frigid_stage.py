from pathlib import Path

import numpy as np
import pandas as pd

from src import frigid_stage


def _key(smiles):  # stand-in metric key: case-insensitive identity, "?" does not parse
    return None if smiles == "?" else smiles.lower()


def test_insert_proposal_goes_to_rank_and_shifts_the_rest():
    assert frigid_stage.insert_proposal(["a", "b", "c", "d"], "x", 3, _key) == ["a", "b", "x", "c", "d"]


def test_insert_proposal_keeps_list_when_key_already_above_rank_or_unparsable():
    assert frigid_stage.insert_proposal(["a", "B", "c"], "b", 3, _key) == ["a", "B", "c"]
    assert frigid_stage.insert_proposal(["a", "b", "c"], "?", 3, _key) == ["a", "b", "c"]


def test_insert_proposal_moves_a_lower_copy_up_and_caps_the_length():
    assert frigid_stage.insert_proposal(["a", "b", "c", "X", "e"], "x", 3, _key) == ["a", "b", "x", "c", "e"]
    assert frigid_stage.insert_proposal([str(i) for i in range(25)], "x", 3, _key)[-1] == "23"


def test_insert_proposal_on_short_list_appends():
    assert frigid_stage.insert_proposal(["a"], "x", 3, _key) == ["a", "x"]


def _write_submission(path: Path) -> bytes:
    pd.DataFrame({"molecule_id": ["m1", "m2", "m3"],
                  "smiles": ["CCO;CCN;CCC", "c1ccccc1;CC(=O)O", "C;CC"]}).to_csv(path, index=False)
    return path.read_bytes()


def _write_order(path: Path) -> None:
    pd.DataFrame({"name": ["m0000", "m0001"], "molecule_id": ["m2", "m1"], "formula": ["", ""], "smiles": ["", ""],
                  "top_raw": [0.1, 0.2]}).to_csv(path, index=False)


def test_merge_without_proposals_leaves_file_byte_identical(tmp_path):
    sub = tmp_path / "submission.csv"
    before = _write_submission(sub)
    _write_order(tmp_path / "order.csv")
    stats = frigid_stage.merge(sub, tmp_path / "missing.csv", tmp_path / "order.csv", log=lambda m: None)
    assert stats["changed"] == 0 and sub.read_bytes() == before
    (tmp_path / "empty.csv").write_text("name,seconds,n_matched,proposals\n")
    frigid_stage.merge(sub, tmp_path / "empty.csv", tmp_path / "order.csv", log=lambda m: None)
    assert sub.read_bytes() == before


def test_merge_inserts_first_proposal_at_rank_3_only_for_processed_molecules(tmp_path):
    sub = tmp_path / "submission.csv"
    _write_submission(sub)
    _write_order(tmp_path / "order.csv")
    pd.DataFrame({"name": ["m0000", "m0001"], "seconds": [1, 1], "n_matched": [3, 3],
                  "proposals": ["CCCC|CCCCC", "CCO|OCC"]}).to_csv(tmp_path / "p.csv", index=False)
    stats = frigid_stage.merge(sub, tmp_path / "p.csv", tmp_path / "order.csv", log=lambda m: None)
    out = pd.read_csv(sub)
    assert stats == {"processed": 2, "with_proposal": 2, "changed": 1, "rejected": 0}
    assert out["smiles"].tolist() == ["CCO;CCN;CCC", "c1ccccc1;CC(=O)O;CCCC", "C;CC"]  # m1: CCO already rank 1


def test_merge_rewrite_keeps_other_rows_identical(tmp_path):
    sub = tmp_path / "submission.csv"
    before = _write_submission(sub).decode().splitlines()
    _write_order(tmp_path / "order.csv")
    pd.DataFrame({"name": ["m0000"], "seconds": [1], "n_matched": [1], "proposals": ["CCCC"]}).to_csv(
        tmp_path / "p.csv", index=False)
    frigid_stage.merge(sub, tmp_path / "p.csv", tmp_path / "order.csv", log=lambda m: None)
    after = sub.read_text().splitlines()
    assert [after[i] for i in (0, 1, 3)] == [before[i] for i in (0, 1, 3)]


def _test_df():
    rows = [("m1", "[M+H]+", [100.0, 150.0]), ("m1", "[M+H]+", [100.0, 120.0, 150.0]), ("m2", "[M-H]-", [90.0]),
            ("m3", "[M+H]+", [80.0]), ("m4", "[M+H]+", [70.0])]
    return pd.DataFrame({"molecule_id": [r[0] for r in rows], "adduct": [r[1] for r in rows],
                         "ms2_mzs": [np.array(r[2]) for r in rows],
                         "ms2_normalized_intensities": [np.ones(len(r[2])) for r in rows],
                         "precursor_mz": 200.0})


def test_select_orders_by_lowest_score_and_skips_unusable_molecules():
    frame = pd.DataFrame({"molecule_id": ["m1", "m2", "m3", "m4"],
                          "smiles": ["CCO;CCN", "CCO", "[NH4+];CC(=O)O", "CC.O;C[N+](C)(C)C;[Na+]"]})
    diag = {"m1": {"top_raw": 0.5}, "m2": {"top_raw": -3.0}, "m3": {"top_raw": 0.2}, "m4": {"top_raw": -9.0}}
    picked = frigid_stage.select(_test_df(), diag, frame)
    # m2: no [M+H]+; m4: no neutral single-fragment formula in its first 3; m3: first neutral is the 2nd candidate
    assert [p["molecule_id"] for p in picked] == ["m3", "m1"]
    assert picked[0]["formula"] == "C2H4O2" and picked[1]["formula"] == "C2H6O"
    assert len(picked[1]["spectrum"]["ms2_mzs"]) == 3  # the [M+H]+ with the most peaks


def test_select_respects_formula_check_and_missing_score():
    frame = pd.DataFrame({"molecule_id": ["m1", "m3"], "smiles": ["CCO", "CCO"]})
    diag = {"m1": {"top_raw": 0.5}, "m3": {}}
    assert frigid_stage.select(_test_df(), diag, frame, valid_formula=lambda f: False) == []
    assert [p["molecule_id"] for p in frigid_stage.select(_test_df(), diag, frame)] == ["m1"]


def test_merge_ignores_a_cut_last_line_and_rejects_only_bad_rows(tmp_path):
    sub = tmp_path / "submission.csv"
    pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO;CCO;CCC", "C;CC"]}).to_csv(sub, index=False)
    _write_order(tmp_path / "order.csv")
    (tmp_path / "p.csv").write_text("name,seconds,n_matched,proposals\nm0000,1,1,CCCC\nm0001,1,1,CCCCCC")  # cut
    stats = frigid_stage.merge(sub, tmp_path / "p.csv", tmp_path / "order.csv", log=lambda m: None)
    assert stats["processed"] == 1 and pd.read_csv(sub)["smiles"].tolist() == ["CCO;CCO;CCC", "C;CC;CCCC"]
    (tmp_path / "p.csv").write_text("name,seconds,n_matched,proposals\nm0001,1,1,CCCC\nm0000,1,1,CCCCC\n")
    stats = frigid_stage.merge(sub, tmp_path / "p.csv", tmp_path / "order.csv", log=lambda m: None)
    # m1 already repeats CCO (as v43 can): its row is rejected and kept, m2 still changes (CCCCC after C;CC)
    assert stats["rejected"] == 1 and pd.read_csv(sub)["smiles"].tolist() == ["CCO;CCO;CCC", "C;CC;CCCCC;CCCC"]


def test_frigid_formula_ok_and_metric_key():
    assert frigid_stage.frigid_formula_ok("C20H24ClNO6") and not frigid_stage.frigid_formula_ok("C10H9BrO")
    assert not frigid_stage.frigid_formula_ok("")
    assert frigid_stage.metric_key("C[C@H](N)C(=O)O") == frigid_stage.metric_key("CC(N)C(=O)O") is not None
    assert frigid_stage.metric_key("not a smiles") is None
