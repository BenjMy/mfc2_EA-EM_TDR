"""The station order must not depend on the order in which the file system lists the TDR files."""
import os

import pandas as pd
import pytest

import data_real


@pytest.mark.parametrize("listing", [[3, 1, 2], [2, 3, 1], [1, 2, 3]])
def test_station_order_does_not_depend_on_directory_listing(tmp_path, monkeypatch, listing):
    tdr_dir = tmp_path / "tdr"
    tdr_dir.mkdir()
    for n in (1, 2, 3):
        pd.DataFrame({
            "Year": [2020], "Month": [8], "Day": [4], "Hour": [0], "Min": [0], "Sec": [0],
            "SWC_15cm_Avg": [0.1 * n], "SWC_30cm_Avg": [0.1 * n],
        }).to_excel(tdr_dir / f"daily_MFC_MTX0{n}.xlsx", index=False)
    coords = tmp_path / "coords.csv"
    coords.write_text("Pos;X;Y\n" + "".join(f"Unit {n};{n};{n}\n" for n in (1, 2, 3)))

    monkeypatch.setattr(os, "listdir", lambda path: [f"daily_MFC_MTX0{n}.xlsx" for n in listing])
    df, _ = data_real.load_tdr_dataframe(str(tdr_dir), str(coords))

    assert df["Unit"].tolist() == ["Unit 1", "Unit 2", "Unit 3"]
