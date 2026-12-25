"""End-to-end: generování → trénink → uložení → načtení → backtest, CLI i webové stránky (Streamlit AppTest)."""

import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from mlfx.backtest import BacktestConfig
from mlfx.cli import main as cli_main
from mlfx.generator import GeneratorConfig
from mlfx.models import ModelConfig
from mlfx.paths import list_model_dirs, models_dir, reports_dir, symbols_dir
from mlfx.pipeline import backtest_chart_html, backtest_model, generate_symbol, symbol_chart_html, train_and_save
from mlfx.training import TrainConfig, load_model, predict_signal

pytestmark = pytest.mark.integration
APP = Path(__file__).resolve().parents[1] / "app"
FAST_FEATURES = ["ret", "range", "jma:5", "jma:50", "jma_slope:5"]


def small_train_cfg(symbol_file: Path, **kw) -> TrainConfig:
    base = dict(
        symbol_file=str(symbol_file), features=FAST_FEATURES, window=8, horizon=4, epochs=3, batch_size=256,
        model=ModelConfig(kind="mlp", hidden=16, layers=1), device="cpu", patience=5,
    )  # fmt: skip
    base.update(kw)
    return TrainConfig(**base)


@pytest.fixture
def generated(isolated_home):
    path, df = generate_symbol(GeneratorConfig(years=0.25, seed=3), "TEST")
    return path, df


def test_full_pipeline(generated):
    path, df = generated
    assert path == symbols_dir() / "TEST15.csv" and path.exists()
    assert "JMA 500" in symbol_chart_html(df)

    history = []
    result = train_and_save(small_train_cfg(path), "e2e", on_epoch=history.append)
    assert len(history) == 3 and history[-1].epoch == 3
    assert result.model_dir == models_dir() / "e2e"
    meta = json.loads((result.model_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["samples"]["train"] > 0 and meta["samples"]["test"] > 0
    assert meta["config"]["features"] == FAST_FEATURES

    # uložený model dává stejný signál jako model v paměti
    model, meta2 = load_model(result.model_dir, device="cpu")
    sig_saved = predict_signal(model, meta2, df)
    sig_mem = predict_signal(result.model, result.meta, df)
    np.testing.assert_allclose(sig_saved, sig_mem, equal_nan=True, rtol=1e-5, atol=1e-6)
    assert np.isnan(sig_saved[:50]).all() and np.isfinite(sig_saved[-100:]).all()
    assert np.nanmax(np.abs(sig_saved)) <= 3  # tanh (±1) · škálování volatilitou (max 3)

    run = backtest_model(result.model_dir, BacktestConfig(threshold=0.0), device="cpu")
    assert list(run.result.metrics.index) == ["train", "val", "test", "all"]
    assert run.result.metrics.loc["test", "trades"] > 0
    assert run.splits.train_end == meta["splits"]["train_end"]
    html = backtest_chart_html(run)
    assert "TEST (out of sample)" in html and '"trades":[[' in html


def test_backtest_on_other_file_is_fully_out_of_sample(generated):
    path, _ = generated
    result = train_and_save(small_train_cfg(path), "other")
    other, _ = generate_symbol(GeneratorConfig(years=0.15, seed=99), "OTHER")
    run = backtest_model(result.model_dir, BacktestConfig(), symbol_file=other, device="cpu")
    assert (run.result.trades["segment"] == "test").all()
    assert list(run.result.metrics.index) == ["test", "all"]


def test_backtest_detects_changed_data(generated):
    path, _ = generated
    result = train_and_save(small_train_cfg(path), "changed")
    generate_symbol(GeneratorConfig(years=0.3, seed=3), "TEST")  # přepíše soubor jinou délkou
    with pytest.raises(ValueError, match="změnila"):
        backtest_model(result.model_dir, BacktestConfig(), device="cpu")


@pytest.mark.parametrize("kind", ["lstm", "transformer"])
def test_other_architectures_and_losses(generated, kind):
    path, _ = generated
    cfg = small_train_cfg(path, model=ModelConfig(kind=kind, hidden=16, layers=1, heads=2), loss="huber", epochs=2)
    result = train_and_save(cfg, f"arch-{kind}")
    model, meta = load_model(result.model_dir, device="cpu")
    assert np.isfinite(predict_signal(model, meta, generated[1])[-10:]).all()


def test_too_little_data(generated):
    path, _ = generated
    with pytest.raises(ValueError, match="Málo vzorků"):
        train_and_save(small_train_cfg(path, max_bars=600, features=["jma:500"]), "tiny")


def test_cli_end_to_end(isolated_home, capsys):
    cli_main(["generate", "--years", "0.2", "--symbol", "CLI", "--seed", "1"])
    csv = symbols_dir() / "CLI15.csv"
    assert csv.exists() and (reports_dir() / "CLI15.html").exists()
    cli_main(["train", str(csv), "--epochs", "2", "--hidden", "16", "--window", "8", "--device", "cpu",
              "--features", *FAST_FEATURES, "--name", "cli"])  # fmt: skip
    cli_main(["backtest", str(models_dir() / "cli")])
    out = capsys.readouterr().out
    assert "Model uložen" in out and "total_pips" in out
    assert (reports_dir() / "backtest_cli.html").exists()


# ------------------------------------------------------------------------------------- webové stránky


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_streamlit_pages_generate_train_backtest(isolated_home):
    gen = AppTest.from_file(str(APP / "pages" / "1_generate.py"), default_timeout=120)
    gen.run()
    assert not gen.exception
    _widget(gen.number_input, "Délka (roky)").set_value(0.2)
    _widget(gen.text_input, "Symbol").set_value("WEB")
    _widget(gen.button, "Vygenerovat a uložit").click()
    gen.run()
    assert not gen.exception, gen.exception
    assert (symbols_dir() / "WEB15.csv").exists()
    assert any("WEB15.csv" in s.value for s in gen.success)

    tr = AppTest.from_file(str(APP / "pages" / "2_train.py"), default_timeout=300)
    tr.run()
    assert not tr.exception
    _widget(tr.number_input, "Max. epoch").set_value(2)
    _widget(tr.number_input, "Okno (svíček)").set_value(8)
    _widget(tr.number_input, "Šířka (hidden)").set_value(16)
    _widget(tr.multiselect, "Featury").set_value(FAST_FEATURES)
    _widget(tr.selectbox, "Zařízení").set_value("cpu")
    _widget(tr.text_input, "Název modelu (prázdné = automaticky)").set_value("web")
    _widget(tr.button, "Spustit trénink").click()
    tr.run()
    assert not tr.exception, tr.exception
    assert (models_dir() / "web" / "model.pt").exists()
    assert any("Model uložen" in s.value for s in tr.success)

    # nastavení tréninku se uložilo a nové spuštění stránky ho načte (název modelu se neukládá)
    again = AppTest.from_file(str(APP / "pages" / "2_train.py"), default_timeout=120)
    again.run()
    assert not again.exception
    assert _widget(again.multiselect, "Featury").value == FAST_FEATURES
    assert _widget(again.number_input, "Max. epoch").value == 2
    assert _widget(again.selectbox, "Zařízení").value == "cpu"
    assert _widget(again.text_input, "Název modelu (prázdné = automaticky)").value == ""

    bt = AppTest.from_file(str(APP / "pages" / "3_backtest.py"), default_timeout=120)
    bt.run()
    assert not bt.exception
    _widget(bt.button, "Spustit backtest").click()
    bt.run()
    assert not bt.exception, bt.exception
    assert [m.label for m in bt.metric][:2] == ["Test: zisk (pips)", "Test: profit factor"]
    assert any(h.value == "Srovnání s jednoduchými strategiemi" for h in bt.subheader)
    assert any("místě z 6" in m.value for m in [*bt.success, *bt.warning, *bt.error])
    assert len(list_model_dirs()) == 1


def test_home_page_renders(isolated_home):
    at = AppTest.from_file(str(APP / "Home.py"))
    at.run()
    assert not at.exception
    assert at.title[0].value.startswith("mlfx")
