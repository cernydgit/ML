"""Příkazová řádka pro stejné tři kroky jako webové UI (vhodné pro dávkové běhy).

    uv run mlfx generate --years 5 --symbol SYNTH
    uv run mlfx train data/symbols/SYNTH15.csv --model mlp --epochs 40
    uv run mlfx backtest models/<název> --threshold 0.1

Každý krok uloží HTML report do ``reports/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .backtest import SIZINGS, BacktestConfig
from .features import DEFAULT_FEATURES
from .generator import GeneratorConfig
from .models import LOSSES, MODEL_KINDS, ModelConfig
from .paths import reports_dir
from .pipeline import backtest_chart_html, backtest_model, generate_symbol, symbol_chart_html, train_and_save
from .training import TrainConfig


def _report(name: str, html: str) -> Path:
    path = reports_dir() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def cmd_generate(a: argparse.Namespace) -> None:
    cfg = GeneratorConfig(
        start=a.start, years=a.years, timeframe_minutes=a.timeframe, start_price=a.price, digits=a.digits,
        annual_volatility=a.volatility, trend_strength=a.trend, seed=a.seed,
    )  # fmt: skip
    path, df = generate_symbol(cfg, a.symbol, a.out)
    print(f"Uloženo {len(df):,} svíček do {path}")
    if not a.no_report:
        print("Report:", _report(f"{path.stem}.html", symbol_chart_html(df, a.jma, title=path.name)))


def cmd_train(a: argparse.Namespace) -> None:
    cfg = TrainConfig(
        symbol_file=a.symbol_file, features=a.features, window=a.window, horizon=a.horizon, loss=a.loss,
        cost=a.cost, spread_pips=a.spread, vol_scale=not a.no_vol_scale, vol_span=a.vol_span, sample_stride=a.stride,
        model=ModelConfig(kind=a.model, hidden=a.hidden, layers=a.layers, dropout=a.dropout),
        epochs=a.epochs, batch_size=a.batch, lr=a.lr, patience=a.patience, max_bars=a.max_bars, device=a.device,
    )  # fmt: skip

    def show(s):
        star = " *" if s.best else ""
        print(f"epocha {s.epoch:4d}  train {s.train_loss:+.4f}  val {s.val_loss:+.4f}  "
              f"hit {100 * s.val_hit_rate:5.1f}%  edge {s.val_edge:+.4f}  {s.seconds:.2f}s{star}")  # fmt: skip

    result = train_and_save(cfg, a.name, on_epoch=show)
    print(f"Model uložen do {result.model_dir} (nejlepší epocha {result.meta['best_epoch']})")


def cmd_backtest(a: argparse.Namespace) -> None:
    bt = BacktestConfig(a.threshold, a.max_positions, a.spread, a.exit_on_weak, a.max_hold, a.sizing)
    run = backtest_model(a.model_dir, bt, a.symbol_file)
    print(run.result.metrics.astype(float).round(2).to_string())
    name = Path(a.model_dir).name
    print("Report:", _report(f"backtest_{name}.html", backtest_chart_html(run, title=name)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mlfx", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="vygenerovat syntetická MT4 data")
    g.add_argument("--symbol", default="SYNTH")
    g.add_argument("--start", default="2020-01-06")
    g.add_argument("--years", type=float, default=5.0)
    g.add_argument("--timeframe", type=int, default=15)
    g.add_argument("--price", type=float, default=1.10)
    g.add_argument("--digits", type=int, default=5)
    g.add_argument("--volatility", type=float, default=0.075, help="roční volatilita (0.075 = 7,5 %%)")
    g.add_argument("--trend", type=float, default=0.05, help="síla trendových režimů")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--jma", type=int, nargs="+", default=[5, 50, 500])
    g.add_argument("--out", default=None, help="adresář (výchozí data/symbols)")
    g.add_argument("--no-report", action="store_true")
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="natrénovat model")
    t.add_argument("symbol_file")
    t.add_argument("--features", nargs="+", default=list(DEFAULT_FEATURES))
    t.add_argument("--window", type=int, default=32)
    t.add_argument("--horizon", type=int, default=1)
    t.add_argument("--loss", choices=LOSSES, default="sharpe")
    t.add_argument("--cost", type=float, default=0.05, help="penalizace velikosti pozice u ztráty profit")
    t.add_argument("--spread", type=float, default=1.0, help="spread v pipech pro náklady za obrat u ztráty sharpe")
    t.add_argument("--no-vol-scale", action="store_true", help="neškálovat pozici volatilitou")
    t.add_argument("--vol-span", type=int, default=96, help="EWMA okno volatility (svíček)")
    t.add_argument("--stride", type=int, default=0, help="krok mezi vzorky (0 = horizont)")
    t.add_argument("--model", choices=MODEL_KINDS, default="mlp")
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--patience", type=int, default=8)
    t.add_argument("--max-bars", type=int, default=0)
    t.add_argument("--device", default="auto")
    t.add_argument("--name", default=None)
    t.set_defaults(func=cmd_train)

    b = sub.add_parser("backtest", help="backtest uloženého modelu")
    b.add_argument("model_dir")
    b.add_argument("--symbol-file", default=None, help="jiná data (celá jako out-of-sample)")
    b.add_argument("--threshold", type=float, default=0.1)
    b.add_argument("--max-positions", type=int, default=1)
    b.add_argument("--spread", type=float, default=1.0, help="spread v pipech")
    b.add_argument("--exit-on-weak", action="store_true")
    b.add_argument("--max-hold", type=int, default=0)
    b.add_argument("--sizing", choices=SIZINGS, default="proportional", help="velikost pozice")
    b.set_defaults(func=cmd_backtest)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
