# econAgents

An unfinished experiment from June 2025. It was meant to become an economic model in which growth is limited by energy, land, water and pollution. The code calls it RRCE, for Resource-Reality Coupled Economics.

It does not work properly. The simulation runs to the end, but its numbers make no sense. In the first three months it simulates, energy per person drops from 6,428 to 10. The files in `results/` hold only zeros and an error message, because the script that writes them looks for the predictions in the wrong place. The files in `docs/`, `notebooks/` and `scripts/` are empty, and so are three of the four test files.

This is what there is:

| Folder | What it does |
|---|---|
| `rrce_framework/core/data` | collects yearly figures for a country from the World Bank, and for the US also from FRED, the data service of the St. Louis Fed |
| `rrce_framework/core/mathematics` | the parts of the model: resources, prices, a currency and an equilibrium solver |
| `rrce_framework/core/models` | the model made of these parts, and two common ones to compare it with (DSGE and VAR) |
| `rrce_framework/core/simulation` | runs the model over time |

## Run the tests

```
git clone https://github.com/mahimn01/econAgents
cd econAgents
python3 -m venv venv
source venv/bin/activate
pip install numpy pandas scipy matplotlib seaborn pyyaml python-dotenv requests pytest
python -m pytest tests
```

There are five tests, and they only cover collecting data.

`python -m rrce_framework --countries US` starts the whole program. It says that it finished successfully even when a country has failed, so read the messages above that line. Collecting data also needs `pip install pandas-datareader wbdata fredapi yfinance`, and `requirements.txt` has everything that was planned.

Only `run_enterprise_analysis.py` uses FRED, which asks for a free key. Put yours into a file called `.env`, in a line like the one in `.env.example`. Without a key, the US figures come from the World Bank only.

## License

MIT
