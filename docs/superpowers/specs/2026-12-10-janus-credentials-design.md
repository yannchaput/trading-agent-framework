# Janus trading credentials — design

Status: approved 2026-12-10. Small change on top of Janus (spec `2026-12-09-janus-portfolio-manager-design.md`).

## Intent

Janus sends every supervised strategy's orders, so it must own the trading keys. Today each strategy process builds
its broker from the `ALPACA_API_*` keys in its own env file, and nothing checks that all Janus strategies trade the
same account: one wrong env file would mix two accounts in one ledger. Putting the trading keys in the Janus config
makes every Janus process trade the same account by construction.

## Goals

- The Janus config `data/janus/janus_config-<mode>.json` holds the trading keys; under `--janus` the broker is built
  from them.
- A strategy keeps its own trading keys in its env file (standalone mode needs them); under `--janus` they are
  ignored, and their presence or absence is never an error.
- Market data and news keys (`ALPACA_DATA_*`, `ALPACA_NEWS_*`) still come from the strategy's env file.
- The dashboard's Janus tab reads the account with the Janus config's keys.

## Non-goals

- Tastytrade under Janus (dividends, uncertain writes and cancel-replace modifies need their own work). Its keys are
  recognised and refused with "not supported yet".
- Recording the account id in the ledger: one key set already means one account.
- Reloading keys at runtime: they are read once at startup; budgets are still read at every order.

## Anti-goals

- A Janus strategy reaching the account with its own env file's trading keys, even only to connect.
- Trading keys leaking into `os.environ` of the process.

## Approaches

1. **Override mapping into `build_broker` (picked).** `build_broker(strategy, env=...)` already reads its settings
   from a mapping. Janus passes `os.environ` with the trading entries replaced: the config's keys, `BROKER=alpaca`
   and `BROKER_API_IS_PAPER` from the config file's mode. No broker code changes.
2. Build `AlpacaBroker` directly in `brokers/janus/setup.py` from the config's keys: duplicates the factory's wiring
   (data and news credentials, connection checks).
3. Write the keys into `os.environ`: leaks them to every component of the process. Rejected (anti-goal).

## Design

- **Config format** (key names are the env-file names, so they can be copy-pasted):

  ```json
  {
    "credentials": {"ALPACA_API_KEY": "...", "ALPACA_API_SECRET": "..."},
    "strategies": [{"name": "bull_bear", "budget": 5000}]
  }
  ```

- **Reading the credentials** (`brokers/janus/config.py`): a new reader returns the config's trading keys and
  raises `ConfigurationError` when:
  - the `credentials` object is missing or empty;
  - it holds both an Alpaca and a Tastytrade key;
  - a set is incomplete or a value is blank (`ALPACA_API_KEY` without `ALPACA_API_SECRET`, or fewer than the three
    `TASTYTRADE_*` keys);
  - the set is Tastytrade: "Janus does not support Tastytrade yet".
  The error never prints a key value. `load_budgets` ignores `credentials`.
- **Endpoint:** the config file's mode decides paper or live (`janus_config-paper.json` → paper endpoint), never the
  strategy's `BROKER` or `BROKER_API_IS_PAPER`.
- **Startup (`main.py` and `brokers/janus/setup.py`):** under `--janus`, the broker is built from the Janus keys
  instead of the strategy's: the strategy's own trading keys never connect. The existing checks stay (strategy
  listed, budgets fit the account). Standalone startup is unchanged.
- **Dashboard (`dashboard/janus_reader.py`):** the Janus tab's account client uses the config's trading keys; the
  data client (daily closes) keeps the first configured strategy's `ALPACA_DATA_*` keys. A config error is shown on
  the tab, as today.
- **Docs and examples:** README Janus section (keys in the config, trading keys in strategy env files ignored under
  Janus), the "Janus" contracts in `brokers/CLAUDE.md`, and the example configs with placeholder keys.
- **Version:** 0.2.1 in both `pyproject.toml` files.

## Tests

- Each refusal of the credentials reader: missing, empty, both sets, incomplete set, blank value, Tastytrade.
- `supervise`/startup under `--janus` builds the broker from the config's keys and the config file's mode, with
  different trading keys and `BROKER_API_IS_PAPER` in the strategy's env, and without any trading keys there.
- The overridden mapping does not change `os.environ`.
- The dashboard's Janus overview uses the config's trading keys.

## Left to the builder

The reader's name and return type, how `main.py` hands the override mapping to `build_broker`, and the test layout.
