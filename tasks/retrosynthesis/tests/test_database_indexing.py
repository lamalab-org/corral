"""Functional-group coverage and provenance of the Phase B search index."""

import hashlib
import importlib
import os
from contextlib import closing
from pathlib import Path

import psycopg2
import pytest
from retrosynthesis.retrosynthesis_utils import detect_functional_groups_in_molecule


@pytest.mark.parametrize(
    ("name", "example", "counterexample"),
    [
        ("pyrazole", "Cn1nccc1", "c1ccc2[nH]ncc2c1"),
        ("1,2,3-triazole", "Cn1nncc1", "Cn1cnnc1"),
        ("azetidine", "FC1CN(C)C1", "C1CNC(=O)1"),
        ("morpholine", "CN1CCOCC1", "N1CCOCCC1"),
        ("piperazine", "CN1CCNCC1", "N1CCOCC1"),
        ("tetrahydropyran", "OC1CCOCC1", "C1CCOC1"),
        ("cyclopropene", "C1=CC1", "C1CC1"),
        ("quinazoline", "c1ccc2ncncc2c1", "c1ccc2nccnc2c1"),
        ("quinazolin-4-one", "O=c1[nH]cnc2ccccc12", "c1ccc2ncncc2c1"),
        ("conjugated diene", "C=CC=C", "C=CCC=C"),
        ("enol ether", "C=COCC", "C=CCOCC"),
        ("boronic acid", "OB(O)c1ccc(Cl)cc1F", "B(O)(O)O"),
        ("phosphonate diester", "CCOP(=O)(C)OCC", "CCOP(=O)(OCC)OCC"),
        ("sulfonyl chloride", "CS(=O)(=O)Cl", "CS(=O)Cl"),
        ("Boc carbamate", "CC(C)(C)OC(=O)NC", "CC(C)(C)OC(=O)C"),
        ("silyl ether", "CO[Si](C)(C)C", "C[Si](C)(C)C"),
    ],
)
def test_reference_route_group(name, example, counterexample):
    assert name in detect_functional_groups_in_molecule(example)
    assert name not in detect_functional_groups_in_molecule(counterexample)


@pytest.fixture
def phase_b(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "database_config"))
    return importlib.import_module("phase_b_production")


@pytest.mark.parametrize("product", ["[CH3:1]O", "[CH3:1][OH:2]"])
def test_unmapped_leaving_atom_cannot_become_a_product_atom(phase_b, product):
    assert phase_b.obtain_bonds(f"[CH3:1]Cl>>{product}") == {
        "formed": ["6-8"],
        "broken": ["6-17"],
        "order_changed": [],
    }


def test_only_genuinely_retained_atoms_mark_a_broken_bond(phase_b):
    # The internal C-C bond in the leaving group has no retained endpoint.
    assert phase_b.obtain_bonds("[OH:1]CC>>[OH2:1]") == {
        "formed": [],
        "broken": ["6-8"],
        "order_changed": [],
    }


def test_solvents_are_excluded_even_when_their_atoms_have_map_numbers(phase_b):
    reaction = "[CH3:1][CH:2]=[CH2:3].[CH3:4][CH2:5][OH:6]>>[CH3:1][CH2:2][CH3:3]"
    assert phase_b.get_functional_groups(reaction) == {
        "formed": [],
        "broken": ["C-C double bond"],
    }


def test_same_group_can_be_transformed_at_two_distinct_sites(phase_b):
    reaction = "[CH3:1][CH:2]([OH:3])[CH2:4][CH:5]=[O:6]>>[CH3:1][C:2](=[O:3])[CH2:4][CH2:5][OH:6]"
    changes = phase_b.get_functional_groups(reaction)
    assert changes == {
        "formed": ["aliphatic hydroxyl", "ketone"],
        "broken": ["aldehyde", "aliphatic hydroxyl"],
    }


@pytest.fixture
def catalog():
    """Run against temporary tables in a configured PostgreSQL/RDKit test session."""
    dsn = os.getenv("RETRO_TEST_DB_DSN")
    if not dsn:
        pytest.skip(
            "Set RETRO_TEST_DB_DSN to run the Phase B database integration test"
        )

    tables = [
        "reactions",
        "bonds",
        "functional_groups",
        "reaction_bonds_formed",
        "reaction_bonds_broken",
        "reaction_bonds_order_changed",
        "reaction_functional_groups_formed",
        "reaction_functional_groups_broken",
    ]
    with closing(psycopg2.connect(dsn)) as conn, conn.cursor() as cursor:
        cursor.execute("SET SESSION search_path = pg_temp, public")
        # Copy schema and indexes only. New identity sequences keep all writes local.
        for table in tables:
            cursor.execute(
                f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING INDEXES)"
            )
        for table, key in (
            ("reactions", "reaction_id"),
            ("bonds", "bond_id"),
            ("functional_groups", "functional_group_id"),
        ):
            cursor.execute(
                f"ALTER TABLE pg_temp.{table} ALTER {key} ADD GENERATED ALWAYS AS IDENTITY"
            )
        cursor.execute(
            "ALTER TABLE pg_temp.reactions ALTER created_at SET DEFAULT now()"
        )
        yield conn, cursor


def test_only_the_representative_supplies_catalog_labels(phase_b, catalog):
    conn, cursor = catalog
    rows = []
    for staging_id, ring_atom in enumerate(("[CH2:5]", "[O:5]"), start=1):
        ring = f"[CH2:3][CH2:4]{ring_atom}[CH2:6][CH2:7]1"
        rows.append(
            {
                "staging_id": staging_id,
                "raw_hash": str(staging_id),
                "mapped_rxn": f"[O:1]=[C:2]1{ring}>>[OH:1][CH:2]1{ring}",
            }
        )

    tracker = phase_b.ErrorTracker(phase_b.DERIVE_VERSION)
    assert (
        phase_b.process_batch(conn, rows, tracker, num_workers=1)["inserted"] == 1
    )
    cursor.execute("SELECT reaction_id, staging_id FROM pg_temp.reactions")
    assert cursor.fetchall() == [(1, 1)]
    labels_query = """SELECT functional_group_key FROM pg_temp.reaction_functional_groups_formed
                      JOIN pg_temp.functional_groups USING (functional_group_id)"""
    cursor.execute(labels_query)
    assert cursor.fetchall() == [("aliphatic hydroxyl",)]

    assert (
        phase_b.process_batch(conn, rows[1:], tracker, num_workers=1)["inserted"]
        == 0
    )
    cursor.execute(labels_query)
    assert cursor.fetchall() == [("aliphatic hydroxyl",)]

    # A representative replay repairs stale labels without replacing the catalog row.
    cursor.execute(
        "INSERT INTO pg_temp.functional_groups (functional_group_key) VALUES ('stale') RETURNING functional_group_id"
    )
    cursor.execute(
        "INSERT INTO pg_temp.reaction_functional_groups_formed VALUES (1, %s)",
        cursor.fetchone(),
    )
    phase_b.process_batch(conn, rows[:1], tracker, num_workers=1)
    cursor.execute(labels_query)
    assert cursor.fetchall() == [("aliphatic hydroxyl",)]
    cursor.execute("SELECT reaction_id, staging_id FROM pg_temp.reactions")
    assert cursor.fetchall() == [(1, 1)]


@pytest.mark.parametrize("separate_batches", [False, True])
def test_colliding_rules_keep_their_ids_across_importers(phase_b, catalog, separate_batches):
    conn, cursor = catalog
    custom = importlib.import_module("add_custom_reactions")
    rows = []
    for staging_id, substituent in enumerate(("[CH3:2]", "[CH2:2][CH3:5]"), start=1):
        amine = f"({substituent})[CH2:3][CH3:4]"
        rows.append({
            "staging_id": staging_id,
            "raw_hash": str(staging_id),
            "mapped_rxn": f"CC(C)(C)OC(=O)[N:1]{amine}>>[NH:1]{amine}",
        })
    narrow, broad = (phase_b.generate_templates(row["mapped_rxn"]) for row in rows)
    fingerprint = narrow["template_hash"]
    assert broad["template_hash"] == fingerprint
    assert narrow["retro_smarts"] != broad["retro_smarts"]
    exact_hash = hashlib.sha256(broad["retro_smarts"].encode()).hexdigest()

    tracker = phase_b.ErrorTracker(phase_b.DERIVE_VERSION)
    duplicate = dict(rows[0], staging_id=3)
    batches = [[rows[0]], [duplicate, rows[1]]] if separate_batches else [[*rows, duplicate]]
    for batch in batches:
        stats = phase_b.process_batch(conn, batch, tracker, num_workers=1)
        assert stats["inserted"] == sum(row["staging_id"] != 3 for row in batch)
    catalog_query = """SELECT reaction_id, template_hash, retro_smarts_template, staging_id
                       FROM pg_temp.reactions ORDER BY staging_id"""
    cursor.execute(catalog_query)
    saved = cursor.fetchall()
    assert [row[1:] for row in saved] == [
        (fingerprint, narrow["retro_smarts"], 1), (exact_hash, broad["retro_smarts"], 2),
    ]
    cursor.execute("SELECT DISTINCT reaction_id FROM pg_temp.reaction_bonds_broken")
    assert {row[0] for row in cursor} == {row[0] for row in saved}

    replay = phase_b.process_batch(conn, rows[::-1], tracker, num_workers=1)
    assert (replay["inserted"], replay["skipped_duplicate"]) == (0, 2)
    for row, (rid, key, _, _) in zip(rows, saved, strict=True):
        result = custom.process_single_reaction(row["mapped_rxn"])
        assert custom.insert_reaction_to_database(conn, result) == {
            "reaction_id": rid, "template_hash": key, "is_updated": True,
        }
    cursor.execute(catalog_query)
    assert cursor.fetchall() == saved
