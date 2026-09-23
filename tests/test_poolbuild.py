import numpy as np

from src import poolbuild


def test_describe_structure_basic_fields():
    d = poolbuild.describe_structure("CCO")
    assert d["inchikey14"] == "LFQSCWFLJHTTHZ"
    assert abs(d["neutral_mass"] - 46.0418648) < 1e-5
    assert d["fingerprint"].dtype == np.uint8 and d["fingerprint"].shape == (256,)
    assert not d["charged"] and not d["multi_fragment"]


def test_describe_structure_keeps_largest_fragment_and_flags_charge():
    salt = poolbuild.describe_structure("CC(=O)[O-].[Na+]")
    assert salt["multi_fragment"]
    assert salt["charged"]  # acetate anion is the largest fragment
    assert salt["smiles"] == "CC(=O)[O-]"


def test_describe_structure_unparsable_returns_none():
    assert poolbuild.describe_structure("not-a-smiles") is None
    assert poolbuild.describe_structure("") is None


def test_assemble_pool_dedupes_prefers_coconut_and_reports():
    ethanol = poolbuild.describe_structure("CCO")
    methanol = poolbuild.describe_structure("CO")
    propanol = poolbuild.describe_structure("CCCO")
    frame, fps, report = poolbuild.assemble_pool(
        coconut=[ethanol, ethanol, None, methanol],
        train=[("LFQSCWFLJHTTHZ", ethanol), ("BDERNNFJNOPAEC", propanol), ("BAD", None)],
    )
    assert sorted(frame["inchikey14"]) == sorted(["LFQSCWFLJHTTHZ", "OKKJLVBELUTLKV", "BDERNNFJNOPAEC"])
    assert frame.set_index("inchikey14").loc["LFQSCWFLJHTTHZ", "source"] == "coconut"
    assert frame.set_index("inchikey14").loc["BDERNNFJNOPAEC", "source"] == "train"
    assert len(fps) == len(frame)
    assert report["coconut_unparsable"] == 1
    assert report["coconut_duplicates"] == 1
    assert report["train_unparsable"] == 1
    assert report["train_key_mismatch"] == 0


def test_key_follows_train_convention_plain_inchikey_not_tautomer_canonical():
    # train's inchikey14 is the plain InChIKey of normalized_smiles (5000/5000 checked);
    # the tautomer-canonical key of this structure would be KRIUNPBAQZGFQA instead
    assert poolbuild.describe_structure("O=C1c2ccccc2-c2n[nH]c3cccc1c23")["inchikey14"] == "ACPOUJIDANTYHO"
