import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from mlfx.generator import GeneratorConfig
from mlfx.settings import load_settings, reset_settings, save_settings, settings_path

APP = Path(__file__).resolve().parents[1] / "app"
DEFAULTS = {"years": 5.0, "digits": 5, "seed": 42, "seasonal": True, "symbol": "SYNTH"}


def test_defaults_when_nothing_saved():
    assert load_settings("x", DEFAULTS) == DEFAULTS


def test_save_load_roundtrip_and_reset(isolated_home):
    values = {"years": 2.5, "digits": 3, "seed": None, "seasonal": False, "symbol": "ABC"}
    path = save_settings("x", values)
    assert path == isolated_home / "settings" / "x.json"
    assert load_settings("x", DEFAULTS, nullable={"seed"}) == values
    assert load_settings("x", DEFAULTS)["seed"] == 42  # bez nullable se None nepřijme
    reset_settings("x")
    assert load_settings("x", DEFAULTS) == DEFAULTS


def test_bad_values_fall_back_to_defaults():
    settings_path("x").parent.mkdir(parents=True, exist_ok=True)
    settings_path("x").write_text(
        json.dumps({"years": "hodně", "digits": 4, "seed": True, "seasonal": 1, "unknown": 1}), encoding="utf-8"
    )
    got = load_settings("x", DEFAULTS)
    assert got == {**DEFAULTS, "digits": 4}
    assert isinstance(load_settings("x", {"years": 1.0, "digits": 5.0})["digits"], float)
    assert load_settings("x", {"years": ["a"]})["years"] == ["a"]  # číslo místo seznamu → výchozí
    save_settings("x", {"features": ["ret", 5], "ok": ["jma:5"]})
    assert load_settings("x", {"features": ["ret"], "ok": []}) == {"features": ["ret"], "ok": ["jma:5"]}
    settings_path("x").write_text("{ poškozený", encoding="utf-8")
    assert load_settings("x", DEFAULTS) == DEFAULTS


def test_generator_config_from_dict_ignores_unknown_keys():
    cfg = GeneratorConfig.from_dict({**GeneratorConfig(years=2).to_dict(), "symbol": "X", "jma_phase": 0})
    assert cfg.years == 2


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_generate_page_remembers_parameters(isolated_home):
    at = AppTest.from_file(str(APP / "pages" / "1_generate.py"), default_timeout=120)
    at.run()
    _widget(at.text_input, "Symbol").set_value("KEEP")
    _widget(at.number_input, "Délka (roky)").set_value(0.2)
    _widget(at.number_input, "Seed (−1 = náhodný)").set_value(-1)
    _widget(at.checkbox, "Denní sezónnost (Asie/Londýn/NY)").uncheck()
    _widget(at.number_input, "Min. délka trendu (svíček)").set_value(20)
    _widget(at.number_input, "Max. délka trendu (svíček)").set_value(90)
    _widget(at.button, "Vygenerovat a uložit").click()
    at.run()
    assert not at.exception, at.exception
    _widget(at.text_input, "JMA periody v grafu").set_value("10, 100")
    at.run()

    saved = json.loads(settings_path("generate").read_text(encoding="utf-8"))
    assert (saved["symbol"], saved["years"], saved["seed"], saved["intraday_seasonality"]) == ("KEEP", 0.2, None, False)
    assert saved["jma_periods"] == "10, 100"
    assert (saved["trend_min_bars"], saved["trend_max_bars"]) == (20, 90)

    fresh = AppTest.from_file(str(APP / "pages" / "1_generate.py"), default_timeout=120)  # nové spuštění
    fresh.run()
    assert not fresh.exception
    assert _widget(fresh.text_input, "Symbol").value == "KEEP"
    assert _widget(fresh.number_input, "Délka (roky)").value == 0.2
    assert _widget(fresh.number_input, "Seed (−1 = náhodný)").value == -1
    assert _widget(fresh.checkbox, "Denní sezónnost (Asie/Londýn/NY)").value is False
    assert _widget(fresh.text_input, "JMA periody v grafu").value == "10, 100"
    assert _widget(fresh.number_input, "Max. délka trendu (svíček)").value == 90

    _widget(fresh.button, "Obnovit výchozí parametry").click()
    fresh.run()
    assert _widget(fresh.text_input, "Symbol").value == "SYNTH"
    assert not settings_path("generate").exists()


def test_generate_page_rejects_max_below_min(isolated_home):
    # starý soubor s nastavením (trend_mean_bars) se načte bez chyby, neznámý klíč se ignoruje
    save_settings("generate", {"years": 0.2, "trend_mean_bars": 200.0})
    at = AppTest.from_file(str(APP / "pages" / "1_generate.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert _widget(at.number_input, "Min. délka trendu (svíček)").value == GeneratorConfig().trend_min_bars
    _widget(at.number_input, "Min. délka trendu (svíček)").set_value(100)
    _widget(at.number_input, "Max. délka trendu (svíček)").set_value(50)
    _widget(at.button, "Vygenerovat a uložit").click()
    at.run()
    assert any("Max. délka trendu" in e.value for e in at.error)
    assert not at.success


def test_every_generator_parameter_has_tooltip(isolated_home):
    at = AppTest.from_file(str(APP / "pages" / "1_generate.py"), default_timeout=120)
    at.run()
    widgets = [*at.text_input, *at.number_input, *at.date_input, *at.selectbox, *at.slider, *at.checkbox]
    assert len(widgets) >= 14
    assert [w.label for w in widgets if not w.help] == []


def test_train_page_migrates_old_settings_to_sharpe(isolated_home, small_bars):
    from mlfx.mt4 import write_mt4_csv
    from mlfx.paths import symbols_dir

    symbols_dir().mkdir(parents=True, exist_ok=True)
    write_mt4_csv(small_bars.iloc[:500], symbols_dir() / "TEST15.csv", 5)
    save_settings("train", {"loss": "profit", "horizon": 8, "epochs": 7})  # uloženo starou verzí
    at = AppTest.from_file(str(APP / "pages" / "2_train.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert _widget(at.selectbox, "Ztráta").value == "sharpe"
    assert _widget(at.number_input, "Horizont cíle").value == 1
    assert _widget(at.number_input, "Max. epoch").value == 7  # ostatní hodnoty zůstaly
